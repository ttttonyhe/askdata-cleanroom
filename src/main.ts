// The enclave's server. Ask (TEE) answers buyers of the dataset whose seller has connected a database. Private search
// answers buyers of the public catalog from the rows that sellers send in.
import { createHash, timingSafeEqual } from "node:crypto";
import { createServer, type IncomingMessage, type ServerResponse } from "node:http";
import { safeValidateUIMessages, type UIMessage } from "ai";
import { z } from "zod";
import { streamAnswer } from "./ask/answer.ts";
import { compare, Sample } from "./ask/compare.ts";
import { embedderLoaded, loadEmbedder } from "./ask/embedder.ts";
import { connectedSeller, connectSeller, sellerStatus, type Seller } from "./ask/seller.ts";
import { check, places } from "./helpers.ts";
import { ENCLAVE_MODEL, modelById, MODELS, verifyInference } from "./models.ts";
import { ORIGIN, provision, serveBuyer } from "./search/room.ts";

const PORT = 8080;
const KB = 1024;
const MB = 1024 * KB;
const HEADERS = { "content-type": "application/json", "cache-control": "no-store", "x-content-type-options": "nosniff" };

// SHA-256 of the token that lets a seller connect a database.
const SELLER_TOKEN = Buffer.from("80c8bcad262d1c2b756950fd7b05899d227a6fc6bf81fe95591d5e8869b3e732", "hex");

const Connect = z.object({ token: z.string().min(1).max(256), database_url: z.url().max(2048) });
const Ask = z.object({
  messages: z.array(z.unknown()).min(1).max(40),
  last_seq: z.int().min(0).max(1_000_000).default(0),
  model: z.string().max(64).default(ENCLAVE_MODEL.id),
});

// How many requests of a kind may be under way. Private search limits its model calls itself, and its places here bound
// the memory its bodies take. Sellers have their own, so that busy buyers never keep their rows out.
const asks = places(4);
const comparisons = places(1);
const searches = places(16);
const deliveries = places(6);

/** A reply other than 200, with a fixed code. The message of any other error can quote a row or a credential, so it stays inside. */
class Refusal extends Error {
  readonly status: number;
  readonly code: string;

  constructor(status: number, code: string) {
    super(code);
    this.status = status;
    this.code = code;
  }
}

async function route(request: IncomingMessage, response: ServerResponse): Promise<void> {
  const path = request.url?.split("?")[0];
  if (request.method === "GET" && path === "/health") {
    const ok = embedderLoaded();
    send(response, ok ? 200 : 503, { ok });
    return;
  }
  if (request.method !== "POST") throw new Refusal(405, "method_not_allowed");
  const signal = leaving(response);

  switch (path) {
    case "/api/status":
      await readJson(request, 16 * KB);
      send(response, 200, { ...sellerStatus(), embedder_loaded: embedderLoaded(), models: MODELS, inference: await verifyInference() });
      return;

    case "/api/seller/connect": {
      const { token, database_url } = parse(Connect, await readJson(request, 16 * KB));
      // The token comes first, so only the seller can learn that a connection is in place.
      if (!timingSafeEqual(createHash("sha256").update(token).digest(), SELLER_TOKEN)) throw new Refusal(401, "bad_token");
      const { state } = sellerStatus();
      if (state === "connecting" || state === "ready") {
        send(response, 409, { state, code: "already_connected" });
        return;
      }
      const result = await connectSeller(database_url);
      send(response, result.state === "ready" ? 200 : 502, result);
      return;
    }

    case "/api/ask": {
      const seller = requireSeller();
      using place = asks();
      if (!place) throw new Refusal(429, "busy");
      const { messages, last_seq, model: id } = parse(Ask, await readJson(request, 2 * MB));
      const model = modelById(id);
      if (!model) throw new Refusal(400, "unknown_model");
      await streamAnswer(seller, { messages: await readMessages(messages), lastSeq: last_seq, model }, response, signal);
      return;
    }

    case "/api/compare": {
      const seller = requireSeller();
      using place = comparisons();
      if (!place) throw new Refusal(429, "busy");
      const sample = parse(Sample, await readJson(request, 10 * MB));
      response.writeHead(200, { ...HEADERS, "content-type": "application/x-ndjson" });
      const emit = (event: unknown) => void response.write(`${JSON.stringify(event)}\n`);
      try {
        await compare(seller, sample, emit, signal);
      } catch {
        if (!signal.aborted) emit({ type: "error", code: "compare_failed" });
      }
      response.end();
      return;
    }

    case "/api/room":
    case "/api/provision": {
      const forBuyers = path === "/api/room";
      using place = forBuyers ? searches() : deliveries();
      if (!place) {
        // Nothing has run yet, so a buyer's page sends the request again. Another status would end its session.
        send(response, forBuyers ? 200 : 429, { error: "busy" });
        return;
      }
      try {
        const { origin, "content-type": type = "" } = request.headers;
        check(/^application\/json(?:;|$)/i.test(type) && (!origin || origin === ORIGIN));
        const body = await readJson(request, 12 * MB);
        send(response, 200, forBuyers ? await serveBuyer(body, signal) : provision(body));
      } catch {
        // Whatever was wrong, the reply is the same, so nobody can probe what the room holds.
        send(response, 400, { error: "request_refused" });
      }
      return;
    }

    default:
      throw new Refusal(404, "not_found");
  }
}

function send(response: ServerResponse, status: number, body: unknown): void {
  response.writeHead(status, HEADERS);
  response.end(JSON.stringify(body));
}

/** Aborts when the client leaves before its response is complete, so that the work behind it can end. */
function leaving(response: ServerResponse): AbortSignal {
  const controller = new AbortController();
  response.once("close", () => {
    if (!response.writableFinished) controller.abort();
  });
  return controller.signal;
}

async function readJson(request: IncomingMessage, limit: number): Promise<unknown> {
  if (Number(request.headers["content-length"] ?? 0) > limit) throw new Refusal(413, "too_large");
  const chunks: Buffer[] = [];
  let size = 0;
  for await (const chunk of request as AsyncIterable<Buffer>) {
    size += chunk.length;
    if (size > limit) throw new Refusal(413, "too_large");
    chunks.push(chunk);
  }
  try {
    return JSON.parse(Buffer.concat(chunks).toString("utf8"));
  } catch {
    throw new Refusal(400, "bad_json");
  }
}

function parse<T>(schema: z.ZodType<T>, value: unknown): T {
  const result = schema.safeParse(value);
  if (!result.success) throw new Refusal(400, "bad_request");
  return result.data;
}

/**
 * The messages the page sends: text from the user and the assistant. A system message would stand beside the room's own
 * instructions, and a file part would have the model library fetch its URL from inside the room.
 */
async function readMessages(messages: unknown[]): Promise<UIMessage[]> {
  const result = await safeValidateUIMessages({ messages });
  const isOurs = ({ role, parts }: UIMessage) => role !== "system" && parts.every(({ type }) => type === "text");
  if (!result.success || !result.data.every(isOurs)) throw new Refusal(400, "bad_messages");
  return result.data;
}

function requireSeller(): Seller {
  const seller = connectedSeller();
  if (!seller) throw new Refusal(503, "not_connected");
  return seller;
}

// A client that trickles its request must not hold a place for Node's default five minutes. A minute is enough for the
// largest body a page sends.
const server = createServer({ headersTimeout: 10_000, requestTimeout: 60_000 }, async (request, response) => {
  try {
    await route(request, response);
  } catch (error) {
    if (response.headersSent) response.destroy();
    else if (error instanceof Refusal) send(response, error.status, { code: error.code });
    else send(response, 500, { code: "internal" });
  }
});

// The server listens first, so requests right after a restart get a clear 503 instead of a gateway error.
server.listen(PORT, "0.0.0.0", () => console.log(`room listening on ${PORT}`));
void verifyInference();
loadEmbedder().then(
  () => console.log("embedder loaded"),
  () => console.log("embedder failed to load"),
);
