// EmbeddingGemma on the enclave's CPU, the model behind the seller's stored vectors. A run computes on the thread that
// calls it, so the model lives in a worker, and this file is both sides of it. One message is one run: jobs that send
// their next message after a reply take turns, and a job that stops asking is over.
import { isMainThread, parentPort, Worker } from "node:worker_threads";
import { AutoConfig, env, LogLevel, mean_pooling, pipeline } from "@huggingface/transformers";
import type { Dataset } from "./seller.ts";

const MODEL = "onnx-community/embeddinggemma-2-ONNX";
const MODEL_FOLDER = new URL("../../models/", import.meta.url).pathname;
const LONGEST_TEXT = 512;
// The tokens of one run with padding, about 2 s on the enclave's two cores. A question waits at most that long.
const RUN_TOKENS = 1024;
const RUN_TEXTS = 64;

type Job = { id: number; texts: string[] };
type Result = { id: number; vectors: Float32Array[] | null };

if (!isMainThread) await serveRuns();

/** The worker: takes as many texts from the front of each request as fit in one run, and replies with their vectors. */
async function serveRuns(): Promise<void> {
  // The weights are part of the image, so the enclave never fetches a model.
  env.allowRemoteModels = false;
  env.allowLocalModels = true;
  env.useFSCache = false;
  env.localModelPath = MODEL_FOLDER;
  // A failed run would log its tokens, a buyer's row or question, and the platform can read this enclave's logs.
  env.logLevel = LogLevel.NONE;

  const config = await AutoConfig.from_pretrained(MODEL);
  // The repository also ships vision and audio towers, which would load too.
  Object.assign(config, { vision_config: null, audio_config: null });
  const { model, tokenizer } = await pipeline("feature-extraction", MODEL, { device: "cpu", dtype: "q8", config });

  const fitting = (texts: string[]): string[] => {
    let longest = 0;
    const end = texts.findIndex((text, i) => {
      longest = Math.max(longest, Math.min(LONGEST_TEXT, tokenizer.encode(text).length));
      return i > 0 && (i + 1) * longest > RUN_TOKENS;
    });
    return end < 0 ? texts : texts.slice(0, end);
  };

  const embed = async (texts: string[]): Promise<Float32Array[]> => {
    const inputs = tokenizer(texts, { padding: true, truncation: true, max_length: LONGEST_TEXT });
    const outputs = await model(inputs);
    const { data, dims } = mean_pooling(outputs.last_hidden_state, inputs.attention_mask).normalize(2, -1);
    const width = dims[1] ?? 0;
    return texts.map((_, i) => (data as Float32Array).slice(i * width, (i + 1) * width));
  };

  parentPort?.on("message", async ({ id, texts }: Job) => {
    const vectors = texts.length ? await embed(fitting(texts)).catch(() => null) : [];
    parentPort?.postMessage({ id, vectors } satisfies Result);
  });
}

let worker: Worker | null = null;
let loaded = false;
let lastId = 0;
const waiting = new Map<number, PromiseWithResolvers<Float32Array[]>>();

/** Whether the model has ever answered here. */
export const embedderLoaded = () => loaded;

function start(): Worker {
  const started = new Worker(new URL(import.meta.url));
  started.on("message", ({ id, vectors }: Result) => {
    loaded = true;
    if (vectors) waiting.get(id)?.resolve(vectors);
    else waiting.get(id)?.reject(new Error("the embedder failed"));
    waiting.delete(id);
  });
  // A worker that cannot load the model or crashes ends here, and the next run starts a new one.
  started.on("error", () => console.log("embedder stopped"));
  started.on("exit", () => {
    worker = null;
    for (const { reject } of waiting.values()) reject(new Error("the embedder stopped"));
    waiting.clear();
  });
  return started;
}

function run(texts: string[]): Promise<Float32Array[]> {
  worker ??= start();
  const id = ++lastId;
  const result = Promise.withResolvers<Float32Array[]>();
  waiting.set(id, result);
  worker.postMessage({ id, texts } satisfies Job);
  return result.promise;
}

/** Resolves once the model is in memory. */
export const loadEmbedder = async (): Promise<void> => void (await run([]));

/** The first `dims` dimensions of every text's vector, one run at a time. Texts of similar length share a run best. */
export async function* embedRuns(texts: string[], dims: number, signal?: AbortSignal): AsyncGenerator<Float32Array[]> {
  for (let done = 0; done < texts.length; ) {
    signal?.throwIfAborted();
    const vectors = await run(texts.slice(done, done + RUN_TEXTS));
    done += vectors.length;
    yield vectors.map((vector) => truncate(vector, dims));
  }
}

export const embedTexts = async (texts: string[], dims: number, signal?: AbortSignal): Promise<Float32Array[]> =>
  (await Array.fromAsync(embedRuns(texts, dims, signal))).flat();

/** Cuts a Matryoshka vector and gives it length one again, without which every cosine would be off. */
function truncate(vector: Iterable<number>, dims: number): Float32Array {
  const head = Float32Array.from(vector).subarray(0, dims);
  const length = Math.hypot(...head) || 1;
  return head.map((value) => value / length);
}

export const dot = (a: Float32Array, b: Float32Array): number => a.reduce((sum, value, i) => sum + value * (b[i] ?? 0), 0);

/** How the seller's pipeline embedded its rows and expects queries. */
type Spec = Dataset["embedding"];

export async function embedQuery(spec: Spec, text: string): Promise<Float32Array> {
  const [vector] = await embedTexts([spec.query_prefix + text], spec.dims);
  return vector as Float32Array;
}

/** One pass, as the pipeline's str.format does, so a title that holds "{text}" or "$&" goes in as written. */
export const documentText = (spec: Spec, title: string, text: string): string =>
  spec.document_template.replace(/\{(title|text)\}/g, (_, field) => (field === "title" ? title : text));

/** Embeds the seller's probe texts and compares them with the stored vectors, which shows that both sides share one space. */
export async function checkProbes(spec: Spec): Promise<number[]> {
  const cosines: number[] = [];
  for (const { text, vector } of spec.probes) cosines.push(dot(await embedQuery(spec, text), truncate(vector, spec.dims)));
  return cosines;
}

export const vectorLiteral = (vector: Float32Array): string => `[${Array.from(vector, (value) => value.toFixed(6)).join(",")}]`;
