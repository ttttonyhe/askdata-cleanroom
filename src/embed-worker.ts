import { setImmediate } from "node:timers/promises";
import { parentPort } from "node:worker_threads";
import { AutoConfig, env, LogLevel, mean_pooling, pipeline, type FeatureExtractionPipeline } from "@huggingface/transformers";
import { EMBEDDING_BATCH_TOKENS, EMBEDDING_MAX_TOKENS, EMBEDDING_MODEL, MODEL_DIR } from "./settings.ts";

export type EmbedRequest = { id: number; texts: string[] } | { id: number; cancel: true };
export type EmbedReply = { id: number; vectors?: Float32Array[] };

// The weights are baked into the image, so the enclave never fetches code-like artifacts at run time.
env.allowRemoteModels = false;
env.allowLocalModels = true;
env.useFSCache = false;
env.localModelPath = MODEL_DIR;
// A failed run would otherwise log its input tensors, the token ids of a buyer's row or question, and the platform
// can read this enclave's logs.
env.logLevel = LogLevel.NONE;

async function load(): Promise<FeatureExtractionPipeline> {
  const config = await AutoConfig.from_pretrained(EMBEDDING_MODEL);
  // The repository also ships vision and audio towers; without these keys transformers.js would load them too.
  Object.assign(config, { vision_config: null, audio_config: null });
  return pipeline("feature-extraction", EMBEDDING_MODEL, { device: "cpu", dtype: "q8", config });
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
async function run(extractor: FeatureExtractionPipeline, texts: string[]): Promise<Float32Array[]> {
  const inputs = extractor.tokenizer(texts, { padding: true, truncation: true, max_length: EMBEDDING_MAX_TOKENS });
  const outputs = await extractor.model(inputs);
  const pooled = mean_pooling(outputs.last_hidden_state, inputs.attention_mask).normalize(2, -1);
  const [count = 0, width = 0] = pooled.dims;
  const data = pooled.data as Float32Array;
  return Array.from({ length: count }, (_, i) => data.slice(i * width, (i + 1) * width));
}

const extractor = load();
// A model that failed to load answers every job with an error rather than ending the worker.
extractor.catch(() => undefined);

type Job = { texts: string[]; groups?: string[][]; vectors: Float32Array[] };

// Jobs in turn order. A job stays here until it finishes or is cancelled, so a cancel that arrives during its run counts.
const jobs = new Map<number, Job>();
let pumping = false;

/** Takes the job's next group through the model and says whether every group is done. */
async function step(job: Job): Promise<boolean> {
  const model = await extractor;
  job.groups ??= batches(model, job.texts);
  const group = job.groups.shift();
  if (group) job.vectors.push(...(await run(model, group)));
  return job.groups.length === 0;
}

// One run at a time. Message handlers only add and drop jobs, and every run waits for a turn of the event loop, so a
// cancel or a new job that arrived meanwhile counts before it. The job that just ran then goes behind the new arrivals,
// so a question's one-line query waits for the run in progress, not for a comparison's whole batch.
async function pump(): Promise<void> {
  if (pumping) return;
  pumping = true;
  let last: [number, Job] | undefined;
  for (;;) {
    await setImmediate();
    if (last && jobs.delete(last[0])) jobs.set(...last);
    const head = jobs.entries().next();
    if (head.done) break;
    last = head.value;
    const [id, job] = last;
    try {
      const finished = await step(job);
      if (finished && jobs.delete(id)) parentPort?.postMessage({ id, vectors: job.vectors } satisfies EmbedReply);
    } catch {
      if (jobs.delete(id)) parentPort?.postMessage({ id } satisfies EmbedReply);
    }
  }
  pumping = false;
}

parentPort?.on("message", (message: EmbedRequest) => {
  if ("cancel" in message) {
    jobs.delete(message.id);
    return;
  }
  jobs.set(message.id, { texts: message.texts, vectors: [] });
  void pump();
});
