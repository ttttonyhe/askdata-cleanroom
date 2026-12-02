import { AutoConfig, env, mean_pooling, pipeline, type FeatureExtractionPipeline } from "@huggingface/transformers";
import type { EmbeddingSpec } from "./dataset.ts";
import { EMBEDDING_BATCH_TOKENS, EMBEDDING_MAX_TOKENS, EMBEDDING_MODEL, MODEL_DIR } from "./settings.ts";

// The weights are baked into the image, so the enclave never fetches code-like artifacts at run time.
env.allowRemoteModels = false;
env.allowLocalModels = true;
env.useFSCache = false;
env.localModelPath = MODEL_DIR;

let loading: Promise<FeatureExtractionPipeline> | undefined;
let loaded = false;

export function loadEmbedder(): Promise<FeatureExtractionPipeline> {
  loading ??= (async () => {
    const config = await AutoConfig.from_pretrained(EMBEDDING_MODEL);
    // The repository also ships vision and audio towers; without these keys transformers.js would load them too.
    Object.assign(config, { vision_config: null, audio_config: null });
    const extractor = await pipeline("feature-extraction", EMBEDDING_MODEL, { device: "cpu", dtype: "q8", config });
    loaded = true;
    return extractor;
  })();
  return loading;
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

// onnxruntime-node runs each inference synchronously on the main thread, and the room answers nothing meanwhile.
// Runs therefore go one at a time, each padded to at most EMBEDDING_BATCH_TOKENS, so the server gets a turn between them.
let queue: Promise<unknown> = Promise.resolve();

function oneAtATime<T>(work: () => Promise<T>): Promise<T> {
  const turn = queue.then(work);
  queue = turn.catch(() => undefined);
  return turn;
}

/** Consecutive texts grouped so that no group, padded to its longest text, exceeds the token budget. */
function batches(extractor: FeatureExtractionPipeline, texts: string[]): string[][] {
  const groups: string[][] = [];
  let group: string[] = [];
  let longest = 0;
  for (const text of texts) {
    const length = Math.min(EMBEDDING_MAX_TOKENS, extractor.tokenizer.encode(text).length);
    if (group.length && (group.length + 1) * Math.max(longest, length) > EMBEDDING_BATCH_TOKENS) {
      groups.push(group);
      group = [];
      longest = 0;
    }
    group.push(text);
    longest = Math.max(longest, length);
  }
  if (group.length) groups.push(group);
  return groups;
}

/**
 * The feature-extraction pipeline's own steps, with an explicit token cap: the tokenizer config allows any length,
 * and an uncapped long row would blow up attention memory on a 2-core enclave.
 */
async function run(extractor: FeatureExtractionPipeline, texts: string[], dims: number): Promise<Float32Array[]> {
  const inputs = extractor.tokenizer(texts, { padding: true, truncation: true, max_length: EMBEDDING_MAX_TOKENS });
  const outputs = await extractor.model(inputs);
  const pooled = mean_pooling(outputs.last_hidden_state, inputs.attention_mask).normalize(2, -1);
  const [count = 0, width = 0] = pooled.dims;
  const data = pooled.data as Float32Array;
  return Array.from({ length: count }, (_, i) => truncate(data.subarray(i * width, (i + 1) * width), dims));
}

/** A signal stops the remaining runs once its caller has gone, so a long batch does not hold the room's slots. */
export async function embedTexts(texts: string[], dims: number, signal?: AbortSignal): Promise<Float32Array[]> {
  signal?.throwIfAborted();
  const extractor = await loadEmbedder();
  const vectors: Float32Array[] = [];
  for (const group of batches(extractor, texts)) {
    // Checked before queueing and again when the turn comes, so a caller that has gone never waits behind others.
    signal?.throwIfAborted();
    const work = () => {
      signal?.throwIfAborted();
      return run(extractor, group, dims);
    };
    vectors.push(...(await oneAtATime(work)));
  }
  return vectors;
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
