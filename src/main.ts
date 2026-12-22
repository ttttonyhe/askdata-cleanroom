import { createHash, timingSafeEqual } from "node:crypto";
import { createServer, type IncomingMessage, type ServerResponse } from "node:http";
import { safeValidateUIMessages, type UIMessage } from "ai";
import { z } from "zod";
import { createPrivateSearch } from "../private-search/http.mjs";
import { answer } from "./agent.ts";
import { embedderLoaded, loadEmbedder } from "./embedder.ts";
import * as models from "./models.ts";
import { busy, connect, connected, roomState } from "./room.ts";
import { INFERENCE, LIMITS, PORT, SELLER_TOKEN_SHA256 } from "./settings.ts";
import { compare, CompareInput, type CompareEvent } from "./similarity.ts";

class HttpError extends Error {
  readonly status: number;
  readonly code: string;

  constructor(status: number, code: string) {
    super(code);
    this.status = status;
    this.code = code;
  }
}

function send(response: ServerResponse, status: number, body: unknown): void {
  response.writeHead(status, { "content-type": "application/json", "cache-control": "no-store" });
  response.end(JSON.stringify(body));
}

/** Aborts when the client leaves before the response is complete, so the model calls and loops it started stop too. */
function abandoned(response: ServerResponse): AbortSignal {
  const controller = new AbortController();
  const leave = () => {
    if (!response.writableFinished) controller.abort();
  };
  if (response.destroyed) leave();
  else response.once("close", leave);
  return controller.signal;
}

async function readJson(request: IncomingMessage, limit: number): Promise<unknown> {
  if (Number(request.headers["content-length"] ?? 0) > limit) throw new HttpError(413, "too_large");
  const chunks: Buffer[] = [];
  let size = 0;
  for await (const chunk of request as AsyncIterable<Buffer>) {
    size += chunk.length;
    if (size > limit) throw new HttpError(413, "too_large");
    chunks.push(chunk);
  }
  try {
    return JSON.parse(Buffer.concat(chunks).toString("utf8"));
  } catch {
    throw new HttpError(400, "bad_json");
  }
}

function parse<T>(schema: z.ZodType<T>, value: unknown): T {
  const result = schema.safeParse(value);
  if (!result.success) throw new HttpError(400, "bad_request");
  return result.data;
}

const tokenMatches = (token: string) =>
  timingSafeEqual(createHash("sha256").update(token).digest(), Buffer.from(SELLER_TOKEN_SHA256, "hex"));

let asking = 0;
let comparing = 0;

// Private search shares this enclave and its models, but none of the seller's database state.
const privateSearch = createPrivateSearch(models);

async function status(): Promise<unknown> {
  const { state, code } = roomState();
  const room = connected();
  return {
    state,
    code,
    dataset: room && { id: room.dataset.id, name: room.dataset.name, revision: room.dataset.revision, n_rows: room.dataset.n_rows },
    probes: room?.probes ?? null,
    connected_at: room?.connectedAt ?? null,
    embedder_loaded: embedderLoaded(),
    models: models.MODELS,
    inference: await models.verifyInference(),
  };
}

const SellerConnect = z.object({ token: z.string().min(1).max(256), database_url: z.string().url().max(2048) });
const Ask = z.object({
  messages: z.array(z.unknown()).min(1).max(LIMITS.askMessages),
  last_seq: z.number().int().min(0).max(1_000_000).default(0),
  model: z.string().max(64).default(INFERENCE.agentModel),
});

async function route(request: IncomingMessage, response: ServerResponse): Promise<void> {
  const path = new URL(request.url ?? "/", "http://room").pathname;

  if (request.method === "GET" && path === "/health") {
    send(response, embedderLoaded() ? 200 : 503, { ok: embedderLoaded() });
    return;
  }
  if (request.method !== "POST") throw new HttpError(405, "method_not_allowed");

  switch (path) {
    case "/api/status": {
      await readJson(request, LIMITS.connectBytes);
      send(response, 200, await status());
      return;
    }

    case "/api/seller/connect": {
      const body = parse(SellerConnect, await readJson(request, LIMITS.connectBytes));
      // The token comes first, so only the seller can learn that a connection is already in place.
      if (!tokenMatches(body.token)) throw new HttpError(401, "bad_token");
      if (busy()) {
        send(response, 409, { state: roomState().state, code: "already_connected" });
        return;
      }
      const state = await connect(body.database_url);
      send(response, state === "ready" ? 200 : 502, roomState());
      return;
    }

    // Each slot is taken before the first await, so two requests arriving together cannot both pass the check.
    case "/api/ask": {
      const room = connected();
      if (!room) throw new HttpError(503, "not_connected");
      if (asking >= LIMITS.concurrentAsks) throw new HttpError(429, "busy");
      asking += 1;
      const signal = abandoned(response);
      try {
        const body = parse(Ask, await readJson(request, LIMITS.askBytes));
        const model = models.MODELS.find((offered) => offered.id === body.model);
        if (!model) throw new HttpError(400, "unknown_model");
        const validated = await safeValidateUIMessages({ messages: body.messages });
        // Only what the page sends: text from the user and the assistant. A caller's system message would sit beside the
        // room's own instructions, and a file part would have the model library fetch its URL from inside the room.
        const foreign = (message: UIMessage) =>
          (message.role !== "user" && message.role !== "assistant") || message.parts.some((part) => part.type !== "text");
        if (!validated.success || validated.data.some(foreign)) throw new HttpError(400, "bad_messages");
        await answer(room, validated.data, body.last_seq, model, response, signal);
      } finally {
        asking -= 1;
      }
      return;
    }

    case "/api/compare": {
      const room = connected();
      if (!room) throw new HttpError(503, "not_connected");
      if (comparing >= LIMITS.concurrentCompares) throw new HttpError(429, "busy");
      comparing += 1;
      const signal = abandoned(response);
      try {
        const input = parse(CompareInput, await readJson(request, LIMITS.compareBytes));
        response.writeHead(200, { "content-type": "application/x-ndjson", "cache-control": "no-store" });
        const emit = (event: CompareEvent) => response.write(`${JSON.stringify(event)}\n`);
        try {
          await compare(room, input, emit, signal);
        } catch {
          if (!signal.aborted) emit({ type: "error", code: "compare_failed" });
        }
        response.end();
      } finally {
        comparing -= 1;
      }
      return;
    }

    case "/api/room":
    case "/api/provision":
      await privateSearch(request, response);
      return;

    default:
      throw new HttpError(404, "not_found");
  }
}

// A client that trickles its request must not hold a slot for Node's default five minutes. A minute covers the largest
// body a page sends, a comparison of about 2.5 MB; Private search's original server allowed 45 s.
const server = createServer({ headersTimeout: 10_000, requestTimeout: 60_000 }, (request, response) => {
  route(request, response).catch((error: unknown) => {
    if (response.headersSent) {
      response.destroy();
      return;
    }
    // Only fixed codes leave the enclave; an error message could quote a row or a credential.
    if (error instanceof HttpError) send(response, error.status, { code: error.code });
    else send(response, 500, { code: "internal" });
  });
});

// Listen first, so requests right after a restart get a clear 503 instead of a gateway error.
server.listen(PORT, "0.0.0.0", () => console.log(`room listening on ${PORT}`));
void loadEmbedder().then(
  () => console.log("embedder loaded"),
  () => console.log("embedder failed to load"),
);
void models.verifyInference();
