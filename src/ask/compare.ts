// Compares a buyer's data with every row of the seller's: all of the buyer's prompts by exact overlap, and a sample of
// their rows by meaning.
import { createHash } from "node:crypto";
import { aborted } from "node:util";
import { matmul, Tensor } from "@huggingface/transformers";
import { z } from "zod";
import { shared, turn } from "../helpers.ts";
import { documentText, dot, embedRuns, embedTexts } from "./embedder.ts";
import { ident, tableOf, templateSql, type Dataset, type Seller } from "./seller.ts";

const DIMS = 256;
const PAGE = 10_000;
// Cosines per matrix product. A product and the loop over it hold the only thread, for about 15 ms with this many.
const PRODUCT = 1_000_000;
const KEY_BYTES = 16;
const MAX_KEYS = 100_000;
// Cosines from alpaca-gpt4 against the seller's alpaca split: a shared prompt with a rewritten answer has a median of
// 0.93 (5th percentile 0.84), and the best match of an unrelated row a median of 0.74.
const NEAR_DUPLICATE = 0.88;
const RELATED = 0.8;
const HISTOGRAM = { from: 0.5, step: 0.05, bins: 10 };

export const Sample = z.object({
  /** The keys of all prompts, joined and in base64. */
  hashes: z.string().max(Math.ceil((MAX_KEYS * KEY_BYTES * 4) / 3) + 4),
  rows: z.array(z.object({ question: z.string().max(1000), answer: z.string().max(2000) })).min(1).max(1000),
});
type Sample = z.infer<typeof Sample>;

type Stage = "loading" | "embedding" | "comparing";
type CompareEvent = { type: "progress"; stage: Stage; done: number; total: number } | ({ type: "report" } & Report);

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

let sellerIndex: (() => Promise<Index>) | undefined;

export async function compare(seller: Seller, sample: Sample, emit: (event: CompareEvent) => void, signal: AbortSignal): Promise<void> {
  const { input } = seller.dataset.roles;
  if (!input) throw new Error("the dataset has no prompts to compare");
  const progress = (stage: Stage, done: number, total: number) => emit({ type: "progress", stage, done, total });
  const load = (sellerIndex ??= shared(() => loadIndex(seller, input)));

  // The seller's rows load while the sample is embedded. Should that fail, the second call tries again.
  void load().catch(() => undefined);
  const rows = sample.rows.length;
  const buyer = await embedSample(seller.dataset, sample.rows, signal, (done) => progress("embedding", done, rows));
  progress("loading", 0, seller.dataset.n_rows);
  // A buyer who leaves gives up their place at once, and the rows go on loading for the next one.
  const index = await Promise.race([load(), aborted(signal, sample).then(() => null)]);
  if (!index) return;
  const { vectors, keys, groups } = index;

  const { buyerBest, sellerBest } = await bestMatches(vectors, buyer, signal, (done) => progress("comparing", done, keys.length));

  const bytes = Buffer.from(sample.hashes, "base64");
  const prompts = new Set<string>();
  for (let at = 0; at + KEY_BYTES <= bytes.length && prompts.size < MAX_KEYS; at += KEY_BYTES) prompts.add(bytes.toString("hex", at, at + KEY_BYTES));

  const found = new Set<string>();
  const byGroup = new Map<string, Report["seller"]["groups"][number]>();
  for (const [at, key] of keys.entries()) {
    const name = groups[at] as string;
    const group = byGroup.get(name) ?? { name, rows: 0, same_prompt: 0, close_in_sample: 0 };
    byGroup.set(name, group);
    group.rows += 1;
    if ((sellerBest[at] as number) >= RELATED) group.close_in_sample += 1;
    if (prompts.has(key)) {
      group.same_prompt += 1;
      found.add(key);
    }
  }

  const near = buyerBest.filter((cosine) => cosine >= NEAR_DUPLICATE).length;
  const related = buyerBest.filter((cosine) => cosine >= RELATED).length - near;
  emit({
    type: "report",
    thresholds: { near_duplicate: NEAR_DUPLICATE, related: RELATED },
    buyer: {
      prompts: prompts.size,
      prompts_found: found.size,
      sample_rows: rows,
      near_duplicate: near,
      related,
      unmatched: rows - near - related,
      histogram: histogramOf(buyerBest),
    },
    seller: { rows: keys.length, groups: [...byGroup.values()].sort((a, b) => b.rows - a.rows) },
  });
}

/** The seller's rows as far as a comparison needs them: vectors joined in one array, prompt keys and groups. */
type Index = { vectors: Float32Array; keys: string[]; groups: string[] };

/** Reads the whole index in one consistent snapshot. */
async function loadIndex(seller: Seller, input: string): Promise<Index> {
  const { sql, dataset } = seller;
  const { roles, n_rows: n } = dataset;
  const group = roles.stratify ? `d.${ident(roles.stratify)}::text` : "null";
  const index: Index = { vectors: new Float32Array(n * DIMS), keys: new Array<string>(n).fill(""), groups: new Array<string>(n).fill("all") };

  await sql.begin("isolation level repeatable read read only", async (tx) => {
    for (let start = 0; start < n; start += PAGE) {
      const rows = await tx.unsafe<{ id: number; prompt: string | null; group: string | null; vector: string }[]>(
        `select d.__row_id as id, d.${ident(input)}::text as prompt, ${group} as group,
                encode(extensions.halfvec_send(extensions.l2_normalize(extensions.subvector(s.embedding, 1, ${DIMS}))), 'base64') as vector
         from ${tableOf(dataset, "data")} d join ${tableOf(dataset, "search")} s using (__row_id)
         where d.__row_id >= $1 and d.__row_id < $2`,
        [start, start + PAGE],
      );
      for (const row of rows) {
        await turn();
        if (row.id < 0 || row.id >= n) throw new Error("row ids are not dense");
        // halfvec_send writes four bytes of header, then half floats with the high byte first.
        const bytes = Buffer.from(row.vector, "base64").swap16();
        index.vectors.set(new Float16Array(bytes.buffer, bytes.byteOffset + 4, DIMS), row.id * DIMS);
        index.keys[row.id] = promptKey(row.prompt ?? "");
        index.groups[row.id] = row.group ?? "all";
      }
    }
  });
  await checkDecoding(seller, index);
  return index;
}

/** The page computes the same key, so a prompt matches only when both sides normalize it alike. */
function promptKey(text: string): string {
  const normalized = text.normalize("NFKC").toLowerCase().replace(/\s+/g, " ").trim();
  return createHash("sha256").update(normalized).digest().toString("hex", 0, KEY_BYTES);
}

/** Embeds three short previews again and expects the vectors that were read. */
async function checkDecoding({ sql, dataset }: Seller, { vectors }: Index): Promise<void> {
  const title = templateSql(dataset.roles.title, dataset);
  const text = templateSql(dataset.roles.text, dataset);
  const rows = await sql.unsafe<{ id: number; title: string; text: string }[]>(
    `select __row_id as id, ${title} as title, ${text} as text from ${tableOf(dataset, "data")}
     where __in_pool and length(${title}) + length(${text}) < 400 order by __row_id limit 3`,
  );
  const again = await embedTexts(rows.map((row) => documentText(dataset.embedding, row.title, row.text)), DIMS);
  for (const [i, { id }] of rows.entries()) {
    if (dot(again[i] as Float32Array, vectors.subarray(id * DIMS, (id + 1) * DIMS)) < 0.99) throw new Error("the stored vectors do not match the embedder");
  }
}

/** The vectors of the buyer's rows as the columns of a matrix. */
async function embedSample({ roles, embedding }: Dataset, rows: Sample["rows"], signal: AbortSignal, progress: (done: number) => void): Promise<Tensor> {
  const texts = rows.map(({ question, answer }) => {
    const values = new Map([
      [roles.input, question],
      [roles.output, answer],
    ]);
    // One pass, so a buyer's text that holds "{answer}" or "$&" goes in as written.
    const fill = (template: string) => template.replace(/\{([^}]+)\}/g, (field, name: string) => values.get(name) ?? field);
    return documentText(embedding, fill(roles.title), fill(roles.text));
  });

  const matrix = new Float32Array(DIMS * rows.length);
  let done = 0;
  // In order of length, so that little of a run is padding.
  for await (const vectors of embedRuns(texts.sort((a, b) => a.length - b.length), DIMS, signal)) {
    for (const vector of vectors) {
      for (const [i, value] of vector.entries()) matrix[i * rows.length + done] = value;
      done += 1;
    }
    progress(done);
  }
  return new Tensor("float32", matrix, [DIMS, rows.length]);
}

/** The highest cosine of every row on either side. */
async function bestMatches(vectors: Float32Array, buyer: Tensor, signal: AbortSignal, progress: (done: number) => void) {
  const buyerBest = new Float32Array(buyer.dims[1] ?? 0).fill(-1);
  const sellerBest = new Float32Array(vectors.length / DIMS);
  const step = Math.ceil(PRODUCT / buyerBest.length);
  for (let start = 0; start < sellerBest.length; start += step) {
    await turn();
    signal.throwIfAborted();
    const end = Math.min(start + step, sellerBest.length);
    const block = new Tensor("float32", vectors.subarray(start * DIMS, end * DIMS), [end - start, DIMS]);
    const cosines = (await matmul(block, buyer)).data as Float32Array;

    let at = 0;
    for (let row = start; row < end; row += 1) {
      let best = -1;
      for (let i = 0; i < buyerBest.length; i += 1) {
        const cosine = cosines[at++] as number;
        if (cosine > best) best = cosine;
        if (cosine > (buyerBest[i] as number)) buyerBest[i] = cosine;
      }
      sellerBest[row] = best;
    }
    progress(end);
  }
  return { buyerBest, sellerBest };
}

function histogramOf(cosines: Float32Array): Report["buyer"]["histogram"] {
  const { from, step, bins } = HISTOGRAM;
  const edge = (bin: number) => Number((from + bin * step).toFixed(2));
  const histogram = Array.from({ length: bins }, (_, bin) => ({ from: edge(bin), to: edge(bin + 1), rows: 0 }));
  for (const cosine of cosines) {
    const bar = histogram[Math.min(bins - 1, Math.floor((cosine - from) / step))];
    if (bar) bar.rows += 1;
  }
  return histogram;
}
