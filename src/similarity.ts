import { createHash } from "node:crypto";
import { matmul, Tensor } from "@huggingface/transformers";
import { z } from "zod";
import { ident } from "./db.ts";
import { templateSql, type Dataset } from "./dataset.ts";
import { documentText, embedTexts } from "./embedder.ts";
import type { Connection } from "./room.ts";
import { SIMILARITY } from "./settings.ts";

export const CompareInput = z.object({
  hashes: z.string().max(Math.ceil((SIMILARITY.maxHashes * 16 * 4) / 3) + 4),
  rows: z
    .array(z.object({ question: z.string().max(1000), answer: z.string().max(2000) }))
    .min(1)
    .max(SIMILARITY.maxSampleRows),
});

export type CompareInput = z.infer<typeof CompareInput>;
export type CompareEvent =
  | { type: "progress"; stage: "loading" | "embedding" | "comparing"; done: number; total: number }
  | ({ type: "report" } & Report)
  | { type: "error"; code: string };

type Report = {
  thresholds: { near_duplicate: number; related: number };
  buyer: {
    prompts: number;
    prompts_found: number;
    sample_rows: number;
    near_duplicate: number;
    related: number;
    unmatched: number;
    histogram: { from: number; to: number; rows: number }[];
  };
  seller: { rows: number; groups: { name: string; rows: number; same_prompt: number; close_in_sample: number }[] };
};

type SellerIndex = { n: number; matrix: Tensor; hashes: string[]; hashSet: Set<string>; groups: string[] };

/** The page computes the same key, so a prompt matches only when both sides normalize it identically. */
export function promptKey(text: string): string {
  const normalized = text.normalize("NFKC").toLowerCase().replace(/\s+/g, " ").trim();
  return createHash("sha256").update(normalized).digest().subarray(0, 16).toString("hex");
}

/** One pass, as the pipeline's str.format does, so a buyer's text that holds "{answer}" or "$&" goes in as written. */
const fill = (template: string, dataset: Dataset, row: { question: string; answer: string }) => {
  const values = new Map([
    [dataset.roles.input, row.question],
    [dataset.roles.output, row.answer],
  ]);
  return template.replace(/\{([^}]+)\}/g, (match, name: string) => values.get(name) ?? match);
};

/** Waits for a shared promise unless the request is abandoned first; the promise keeps running for the next request. */
function unlessAbandoned<T>(promise: Promise<T>, signal: AbortSignal): Promise<T> {
  signal.throwIfAborted();
  return Promise.race([promise, new Promise<never>((_, reject) => signal.addEventListener("abort", () => reject(signal.reason), { once: true }))]);
}

const indexes = new WeakMap<Connection, Promise<SellerIndex>>();

/** Every seller row's prompt key, group and first 256 vector dimensions, read once in one consistent snapshot. */
async function loadIndex(connection: Connection, report: (done: number, total: number) => void): Promise<SellerIndex> {
  const { dataset, sql } = connection;
  const question = dataset.roles.input;
  if (!question) throw new Error("the dataset has no input role to compare prompts on");
  const schema = ident(dataset.schema_name);
  const group = dataset.roles.stratify ? `d.${ident(dataset.roles.stratify)}::text` : "null";
  const n = dataset.n_rows;
  const dims = SIMILARITY.dims;

  const matrix = new Float32Array(dims * n);
  const hashes = new Array<string>(n).fill("");
  const groups = new Array<string>(n).fill("all");

  await sql.begin("isolation level repeatable read read only", async (tx) => {
    for (let start = 0; start < n; start += SIMILARITY.loadBatch) {
      const rows = await tx.unsafe<{ id: number; q: string | null; g: string | null; v: string }[]>(
        `select d.__row_id as id, d.${ident(question)}::text as q, ${group} as g,
                encode(extensions.halfvec_send(extensions.l2_normalize(extensions.subvector(s.embedding, 1, ${dims}))), 'base64') as v
         from ${schema}.data d join ${schema}.search s using (__row_id)
         where d.__row_id >= $1 and d.__row_id < $2`,
        [start, start + SIMILARITY.loadBatch],
      );
      for (const row of rows) {
        if (row.id < 0 || row.id >= n) throw new Error("row ids are not dense");
        // halfvec_send: int16 dimension, int16 unused, then big-endian float16 values.
        const bytes = Buffer.from(row.v, "base64");
        const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
        for (let d = 0; d < dims; d += 1) matrix[d * n + row.id] = view.getFloat16(4 + 2 * d, false);
        hashes[row.id] = promptKey(row.q ?? "");
        groups[row.id] = row.g ?? "all";
      }
      report(Math.min(start + SIMILARITY.loadBatch, n), n);
    }
  });

  await selfCheck(connection, matrix, n);
  return { n, matrix: new Tensor("float32", matrix, [dims, n]), hashes, hashSet: new Set(hashes), groups };
}

/** Re-embeds three short preview rows and expects the loaded vectors back, which catches decoding mistakes. */
async function selfCheck(connection: Connection, matrix: Float32Array, n: number): Promise<void> {
  const { dataset, sql } = connection;
  const title = templateSql(dataset.roles.title, dataset);
  const text = templateSql(dataset.roles.text, dataset);
  const rows = await sql.unsafe<{ id: number; title: string; text: string }[]>(
    `select __row_id as id, ${title} as title, ${text} as text from ${ident(dataset.schema_name)}.data
     where __in_pool and length(${title}) + length(${text}) < 400 order by __row_id limit 3`,
  );
  const vectors = await embedTexts(
    rows.map((row) => documentText(dataset.embedding, row.title, row.text)),
    SIMILARITY.dims,
  );
  rows.forEach((row, i) => {
    let cosine = 0;
    const vector = vectors[i] ?? new Float32Array(SIMILARITY.dims);
    for (let d = 0; d < SIMILARITY.dims; d += 1) cosine += (vector[d] ?? 0) * (matrix[d * n + row.id] ?? 0);
    if (cosine < 0.99) throw new Error("the stored vectors do not match the embedder");
  });
}

function decodeKeys(base64: string): Set<string> {
  const bytes = Buffer.from(base64, "base64");
  const keys = new Set<string>();
  for (let i = 0; i + 16 <= bytes.length && keys.size < SIMILARITY.maxHashes; i += 16) keys.add(bytes.subarray(i, i + 16).toString("hex"));
  return keys;
}

/**
 * Compares the buyer's data with every seller row. Exact prompt overlap uses all of the buyer's prompt keys; the
 * semantic part uses the buyer's sample, so the seller-side share of close rows is a lower bound.
 */
export async function compare(
  connection: Connection,
  input: CompareInput,
  emit: (event: CompareEvent) => void,
  signal: AbortSignal,
): Promise<void> {
  let index = indexes.get(connection);
  if (!index) {
    index = loadIndex(connection, (done, total) => emit({ type: "progress", stage: "loading", done, total }));
    index.catch(() => indexes.delete(connection));
    indexes.set(connection, index);
  }
  const seller = await unlessAbandoned(index, signal);
  const { dataset } = connection;

  const keys = decodeKeys(input.hashes);
  let promptsFound = 0;
  for (const key of keys) if (seller.hashSet.has(key)) promptsFound += 1;

  const rows = [...input.rows].sort((a, b) => a.question.length + a.answer.length - (b.question.length + b.answer.length));
  const buyer = new Float32Array(rows.length * SIMILARITY.dims);
  for (let start = 0; start < rows.length; start += SIMILARITY.batchRows) {
    signal.throwIfAborted();
    const batch = rows.slice(start, start + SIMILARITY.batchRows);
    const texts = batch.map((row) => documentText(dataset.embedding, fill(dataset.roles.title, dataset, row), fill(dataset.roles.text, dataset, row)));
    const vectors = await embedTexts(texts, SIMILARITY.dims, signal);
    vectors.forEach((vector, i) => buyer.set(vector, (start + i) * SIMILARITY.dims));
    emit({ type: "progress", stage: "embedding", done: Math.min(start + SIMILARITY.batchRows, rows.length), total: rows.length });
  }

  const buyerBest = new Float32Array(rows.length).fill(-1);
  const sellerBest = new Float32Array(seller.n).fill(-1);
  for (let start = 0; start < rows.length; start += SIMILARITY.matmulRows) {
    signal.throwIfAborted();
    const count = Math.min(SIMILARITY.matmulRows, rows.length - start);
    const block = new Tensor("float32", buyer.slice(start * SIMILARITY.dims, (start + count) * SIMILARITY.dims), [count, SIMILARITY.dims]);
    const scores = (await matmul(block, seller.matrix)).data as Float32Array;
    for (let i = 0; i < count; i += 1) {
      let best = -1;
      for (let j = 0; j < seller.n; j += 1) {
        const score = scores[i * seller.n + j] ?? -1;
        if (score > best) best = score;
        if (score > (sellerBest[j] ?? -1)) sellerBest[j] = score;
      }
      buyerBest[start + i] = best;
    }
    emit({ type: "progress", stage: "comparing", done: start + count, total: rows.length });
  }

  let near = 0;
  let related = 0;
  const bins = Math.round((1 - SIMILARITY.histogramFrom) / SIMILARITY.histogramStep);
  const histogram = Array.from({ length: bins }, (_, i) => ({
    from: Number((SIMILARITY.histogramFrom + i * SIMILARITY.histogramStep).toFixed(2)),
    to: Number((SIMILARITY.histogramFrom + (i + 1) * SIMILARITY.histogramStep).toFixed(2)),
    rows: 0,
  }));
  for (const score of buyerBest) {
    if (score >= SIMILARITY.nearDuplicate) near += 1;
    else if (score >= SIMILARITY.related) related += 1;
    const bin = Math.min(bins - 1, Math.floor((score - SIMILARITY.histogramFrom) / SIMILARITY.histogramStep));
    const slot = histogram[bin];
    if (slot) slot.rows += 1;
  }

  const byGroup = new Map<string, { rows: number; same_prompt: number; close_in_sample: number }>();
  for (let j = 0; j < seller.n; j += 1) {
    const name = seller.groups[j] ?? "all";
    const entry = byGroup.get(name) ?? { rows: 0, same_prompt: 0, close_in_sample: 0 };
    entry.rows += 1;
    if (keys.has(seller.hashes[j] ?? "")) entry.same_prompt += 1;
    if ((sellerBest[j] ?? -1) >= SIMILARITY.related) entry.close_in_sample += 1;
    byGroup.set(name, entry);
  }

  emit({
    type: "report",
    thresholds: { near_duplicate: SIMILARITY.nearDuplicate, related: SIMILARITY.related },
    buyer: {
      prompts: keys.size,
      prompts_found: promptsFound,
      sample_rows: rows.length,
      near_duplicate: near,
      related,
      unmatched: rows.length - near - related,
      histogram,
    },
    seller: {
      rows: seller.n,
      groups: [...byGroup.entries()].map(([name, entry]) => ({ name, ...entry })).sort((a, b) => b.rows - a.rows),
    },
  });
}
