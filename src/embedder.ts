import { Worker } from "node:worker_threads";
import type { EmbeddingSpec } from "./dataset.ts";
import type { EmbedReply, EmbedRequest } from "./embed-worker.ts";

// onnxruntime-node runs each inference synchronously on the calling thread. Here that froze the server for every run
// of a comparison, and a streamed answer, which needs a turn of the event loop for each chunk it decrypts, advanced
// one chunk per run. So the model lives in a worker, and this thread only posts texts.
let worker: Worker | undefined;
let loaded = false;
let lastId = 0;
const jobs = new Map<number, PromiseWithResolvers<Float32Array[]>>();

function embedder(): Worker {
  if (worker) return worker;
  const spawned = new Worker(new URL("./embed-worker.ts", import.meta.url));
  spawned.on("message", ({ id, vectors }: EmbedReply) => {
    const job = jobs.get(id);
    jobs.delete(id);
    if (vectors) {
      loaded = true;
      job?.resolve(vectors);
    } else job?.reject(new Error("the embedder failed"));
  });
  // Without a listener a crash in the worker would end the room; the exit handler then fails every waiting job.
  spawned.on("error", () => console.log("embedder stopped"));
  // The next call starts a new worker, so `loaded` keeps meaning that the model loads here and /health stays up.
  spawned.on("exit", () => {
    worker = undefined;
    for (const job of jobs.values()) job.reject(new Error("the embedder stopped"));
    jobs.clear();
  });
  worker = spawned;
  return spawned;
}

function embed(texts: string[], signal?: AbortSignal): Promise<Float32Array[]> {
  signal?.throwIfAborted();
  const target = embedder();
  const id = (lastId += 1);
  const job = Promise.withResolvers<Float32Array[]>();
  jobs.set(id, job);
  target.postMessage({ id, texts } satisfies EmbedRequest);
  // A caller that has gone is released at once; the worker drops the job before its next run, or before its first.
  const abort = () => {
    if (!jobs.delete(id)) return;
    target.postMessage({ id, cancel: true } satisfies EmbedRequest);
    job.reject(signal?.reason);
  };
  signal?.addEventListener("abort", abort, { once: true });
  return job.promise.finally(() => signal?.removeEventListener("abort", abort));
}

/** Resolves once the worker holds the model; the room calls it at boot and before a seller connects. */
export async function loadEmbedder(): Promise<void> {
  await embed([]);
}

export const embedderLoaded = () => loaded;

/** Cuts a Matryoshka vector to its first dims and renormalizes; skipping the renormalization skews every cosine. */
export function truncate(vector: ArrayLike<number>, dims: number): Float32Array {
  const head = Float32Array.from({ length: dims }, (_, i) => vector[i] ?? 0);
  let norm = 0;
  for (const value of head) norm += value * value;
  const scale = 1 / (Math.sqrt(norm) || 1);
  return head.map((value) => value * scale);
}

export function dot(a: Float32Array, b: Float32Array): number {
  let sum = 0;
  for (let i = 0; i < a.length; i += 1) sum += (a[i] ?? 0) * (b[i] ?? 0);
  return sum;
}

export async function embedTexts(texts: string[], dims: number, signal?: AbortSignal): Promise<Float32Array[]> {
  return (await embed(texts, signal)).map((vector) => truncate(vector, dims));
}

export async function embedQuery(spec: EmbeddingSpec, text: string, dims = spec.dims): Promise<Float32Array> {
  const [vector] = await embedTexts([spec.query_prefix + text], dims);
  if (!vector) throw new Error("the embedder returned no vector");
  return vector;
}

/** One pass, as the pipeline's str.format does, so a title holding "{text}" or "$&" goes in as written. */
export const documentText = (spec: EmbeddingSpec, title: string, text: string) =>
  spec.document_template.replace(/\{(title|text)\}/g, (_match, field: string) => (field === "title" ? title : text));

/** The seller's pipeline stored these probe vectors; matching them shows queries land in the same space as the rows. */
export async function checkProbes(spec: EmbeddingSpec): Promise<number[]> {
  const cosines: number[] = [];
  for (const probe of spec.probes) cosines.push(dot(await embedQuery(spec, probe.text), truncate(probe.vector, spec.dims)));
  return cosines;
}

export function vectorLiteral(vector: Float32Array): string {
  return `[${Array.from(vector, (value) => value.toFixed(6)).join(",")}]`;
}
