// Private search: who may send what, for how long, and which operation answers. The site signs each session's catalog,
// sellers sign the rows they approve, and buyers' requests are answered from both.
import { createPublicKey, randomBytes, verify, type KeyObject } from "node:crypto";
import { readFileSync } from "node:fs";
import { isDeepStrictEqual } from "node:util";
import { z } from "zod";
import { check, places } from "../helpers.ts";
import { modelById, MODELS, verifyInference } from "../models.ts";
import { inspectDataset, searchIndex } from "./agent.ts";
import { find, hitOf, Listing, type Catalog } from "./catalog.ts";
import { assess, MAX_DRAW, review, REVIEW_ROWS } from "./quality.ts";
import { Column, LIMITS, readText } from "./rows.ts";

const MINUTE = 60_000;
const DatasetId = z.string().regex(/^(?:combined|product|demo)_[a-f0-9]{64}$/);

function publicKey(encoded: string): KeyObject {
  const key = createPublicKey({ key: Buffer.from(encoded, "base64"), format: "der", type: "spki" });
  check(key.asymmetricKeyType === "ed25519" && key.export({ format: "der", type: "spki" }).toString("base64") === encoded);
  return key;
}

// The site's origin and the public keys of the site and of every seller are part of the image. A malformed file stops the build.
const policy = z
  .object({ origin: z.string().startsWith("https://"), issuer: z.string(), sellers: z.record(DatasetId, z.string()) })
  .refine(({ origin, issuer, sellers }) => new URL(origin).origin === origin && !Object.values(sellers).includes(issuer))
  .parse(JSON.parse(readFileSync(new URL("./policy.json", import.meta.url), "utf8")));
const issuer = publicKey(policy.issuer);
const sellers = new Map(Object.entries(policy.sellers).map(([id, key]) => [id, publicKey(key)]));

type Session = { listings: Listing[]; until: number; requests: number };
type Snapshot = { column: Column | null; iat: number; until: number };
const sessions = new Map<string, Session>();
const snapshots = new Map<string, Snapshot>();
const spentGrants = new Map<string, { until: number }>();

function forgetExpired(): void {
  const now = Date.now();
  for (const kept of [sessions, snapshots, spentGrants]) for (const [key, { until }] of kept) if (until <= now) kept.delete(key);
}
setInterval(forgetExpired, MINUTE / 2).unref();

export const ORIGIN = policy.origin;

const Signed = z.object({ payload: z.string(), signature: z.string().length(86) });
type Signed = z.infer<typeof Signed>;
const Claim = z.object({ aud: z.literal(ORIGIN), iat: z.int() });

/** Reads what somebody signed for this room within the last minute. The signature covers the exact bytes. */
function readSigned<T extends z.infer<typeof Claim>>({ payload, signature }: Signed, key: KeyObject, claim: z.ZodType<T>): T {
  check(verify(null, Buffer.from(payload), key, Buffer.from(signature, "base64url")));
  const signed = claim.parse(JSON.parse(payload));
  const age = Date.now() - signed.iat;
  check(age >= -5_000 && age < MINUTE);
  return signed;
}

const SellerMessage = Signed.extend({ id: DatasetId });
const SellerClaim = Claim.extend({
  kind: z.literal("seller-v1"),
  id: DatasetId,
  rows: z.array(z.string()).max(LIMITS.seller.rows),
  // The rows a seller lets buyers read and have reviewed. The others only ever count.
  reviewIndices: z.array(z.int().nonnegative()).max(200).default([]),
}).refine(({ rows, reviewIndices }) => new Set(reviewIndices).size === reviewIndices.length && reviewIndices.every((at) => at < rows.length));

/** Takes a seller's signed snapshot. A newer one replaces the older, and an empty one takes the rows back. */
export function provision(body: unknown): { accepted: true } {
  forgetExpired();
  const { id, ...envelope } = SellerMessage.parse(body);
  const key = sellers.get(id);
  check(key);
  const claim = readSigned(envelope, key, SellerClaim);
  const held = snapshots.get(id);
  check(claim.id === id && (!held || held.iat < claim.iat));

  const readable = new Set(claim.reviewIndices);
  // The previews come first, so what one of them counts as never depends on a row that a buyer cannot read.
  const rows = [...claim.reviewIndices.map((at) => claim.rows[at] as string), ...claim.rows.filter((_, at) => !readable.has(at))];

  let column = held?.column ?? null;
  // Sellers renew a snapshot before it expires. The same rows keep the column, and with it everything measured on it.
  const renewed = column?.previews.length === readable.size && isDeepStrictEqual(column.rows, rows);
  if (!renewed) column = rows.length ? new Column(rows, LIMITS.seller, readable.size) : null;

  const others = [...snapshots].reduce((sum, [other, snapshot]) => sum + (other === id ? 0 : (snapshot.column?.characters ?? 0)), 0);
  check(others + (column?.characters ?? 0) <= 32_000_000);
  snapshots.set(id, { column, iat: claim.iat, until: claim.iat + 60 * MINUTE });
  return { accepted: true };
}

const CatalogClaim = Claim.extend({
  kind: z.literal("catalog-v1"),
  jti: z.string().regex(/^[a-f0-9]{32}$/),
  catalog: z
    .array(
      z.strictObject({
        id: DatasetId,
        title: z.string().min(1).max(180),
        supplier: z.string().max(180),
        description: z.string().max(600),
      }),
    )
    .max(1_500),
});

/** Opens a session on a catalog the site has signed for one buyer. A grant works once. */
function openSession(grant: Signed): { token: string; until: number } {
  const { jti, iat, catalog } = readSigned(grant, issuer, CatalogClaim);
  check(!spentGrants.has(jti) && new Set(catalog.map(({ id }) => id)).size === catalog.length);
  const token = randomBytes(32).toString("hex");
  const until = iat + 10 * MINUTE;
  spentGrants.set(jti, { until });
  // Anyone may open the public page, so a full room drops its oldest session instead of locking everyone out. That
  // page's next request reads session_expired, which it answers with a fresh grant.
  const [oldest] = sessions.keys();
  if (oldest && sessions.size >= 48) sessions.delete(oldest);
  sessions.set(token, { listings: catalog.map((item) => new Listing(item)), until, requests: 120 });
  return { token, until };
}

/** A text within its limit, also once it is normalized. */
const Text = (longest: number, { blank = false } = {}) => z.string().refine((value) => readText(value, longest, { blank }) !== null);
const Question = Text(1_000).trim();
const MaybeQuestion = Text(1_000, { blank: true }).trim();
const Model = z.string().transform((id) => {
  const model = modelById(id);
  check(model);
  return model;
});
const Rows = z.array(z.string()).max(LIMITS.buyer.rows);
const Reviewed = z.array(Text(LIMITS.buyer.row)).min(1).max(REVIEW_ROWS);
const Size = z.int().min(1).max(MAX_DRAW);

const Input = z.discriminatedUnion("op", [
  z.strictObject({ op: z.literal("status") }),
  z.strictObject({ op: z.literal("search"), text: MaybeQuestion }),
  z.strictObject({ op: z.literal("agent"), model: Model, text: Question }),
  z.strictObject({
    op: z.literal("inspect"),
    model: Model,
    datasetId: z.string(),
    text: MaybeQuestion,
    history: z.array(z.strictObject({ question: Question, answer: Text(1_200).trim() })).max(4),
    rows: Rows.optional(),
  }),
  z.discriminatedUnion("source", [
    z.strictObject({ op: z.literal("quality"), source: z.literal("seller"), datasetId: z.string(), size: Size }),
    z.strictObject({ op: z.literal("quality"), source: z.literal("buyer"), rows: Rows, size: Size }),
  ]),
  z.discriminatedUnion("source", [
    z.strictObject({ op: z.literal("review"), source: z.literal("seller"), datasetId: z.string(), rows: Reviewed }),
    z.strictObject({ op: z.literal("review"), source: z.literal("buyer"), rows: Reviewed }),
  ]),
]);

const modelCalls = places(6);

/**
 * Runs a call to a model if a place is free. Such calls take long and cost money, so they have a limit of their own and
 * never keep anyone from the rest.
 */
async function callModel<T>(run: () => Promise<T>): Promise<T | { error: "busy" }> {
  using place = modelCalls();
  return place ? await run() : { error: "busy" };
}

/** Runs one operation. An error in its reply is for the page to show, and anything thrown refuses the request. */
async function answer(input: z.infer<typeof Input>, { listings, rows }: Catalog, signal: AbortSignal): Promise<unknown> {
  switch (input.op) {
    case "status":
      return { datasets: listings.length, withRows: rows.size, models: MODELS, inference: await verifyInference() };

    case "search": {
      const found = await find(listings, input.text);
      return { total: found.length, hits: found.slice(0, 50).map((listing) => hitOf(listing, rows)) };
    }

    case "agent":
      return callModel(() => searchIndex({ listings, rows }, input.text, input.model, signal));

    case "inspect": {
      const { datasetId, text: question, history, model } = input;
      check(question || input.rows);
      const listing = listings.find(({ id }) => id === datasetId);
      if (!listing) return { error: "dataset_unavailable" };
      const column = rows.get(datasetId);
      if (input.rows && !column) return { error: "no_rows" };
      const sample = input.rows ? new Column(input.rows, LIMITS.buyer) : null;
      return callModel(() => inspectDataset({ listing, column, question, history, sample, model, signal }));
    }

    case "quality": {
      // Buyers may read every row of their own, so nothing about them is withheld.
      const column = input.source === "buyer" ? new Column(input.rows, LIMITS.buyer, input.rows.length) : rows.get(input.datasetId);
      return column ? assess(column, input.size) : { error: "no_rows" };
    }

    case "review": {
      if (input.source === "seller") {
        const column = rows.get(input.datasetId);
        if (!column) return { error: "no_rows" };
        if (!column.hasPreviews(input.rows)) return { error: "no_preview" };
      }
      return callModel(() => review(input.rows, signal));
    }
  }
}

const BuyerBody = z.union([
  z.strictObject({ grant: Signed }),
  z.strictObject({ token: z.string().regex(/^[a-f0-9]{64}$/), input: z.unknown() }),
]);

/** Opens a session for a grant, or answers a request in one. The signal ends the work for a buyer who has left. */
export async function serveBuyer(body: unknown, signal: AbortSignal): Promise<unknown> {
  forgetExpired();
  const message = BuyerBody.parse(body);
  if ("grant" in message) return openSession(message.grant);

  // This reply promises that the request has not run, so the page may send it again in a new session.
  const session = sessions.get(message.token);
  if (!session) return { error: "session_expired" };
  session.requests -= 1;
  if (session.requests === 0) sessions.delete(message.token);

  const rows = new Map<string, Column>();
  for (const { id } of session.listings) {
    const column = snapshots.get(id)?.column;
    if (column) rows.set(id, column);
  }
  return answer(Input.parse(message.input), { listings: session.listings, rows }, signal);
}
