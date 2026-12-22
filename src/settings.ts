// Everything that shapes what the enclave does is a constant here, so it is measured with the image. The only
// runtime inputs are the two inference keys; the seller's database credential arrives later over an attested channel.

export const PORT = 8080;

export const DATASET_ID = "voiceassistant-100k";

// SHA-256 of the seller's token. Only the holder of the token can connect data.
export const SELLER_TOKEN_SHA256 = "80c8bcad262d1c2b756950fd7b05899d227a6fc6bf81fe95591d5e8869b3e732";

export const INFERENCE = {
  enclaveURL: "https://inference.tinfoil.sh",
  configRepo: "tinfoilsh/confidential-model-router",
  baseURL: "https://inference.tinfoil.sh/v1/",
  agentModel: "gpt-oss-120b",
  labelModel: "gpt-oss-120b",
} as const;

// Closed models run outside the enclave, behind one gateway that speaks OpenAI's Responses API and Anthropic's Messages
// API. Their providers are trusted, not attested: prompts reach them over ordinary TLS.
export const GATEWAY_URL = "https://discovery-api.intern-ai.org.cn/v1";

export const EMBEDDING_MODEL = "onnx-community/embeddinggemma-2-ONNX";
export const EMBEDDING_MAX_TOKENS = 512;
// Padded tokens per inference run. Jobs in the embedding worker take turns run by run, so this bounds how long a
// question's query waits behind a comparison: 16 rows of 512 tokens took 14 s on the 2-vCPU enclave, 1,024 about 2 s.
export const EMBEDDING_BATCH_TOKENS = 1024;
export const MODEL_DIR = new URL("../models/", import.meta.url).pathname;
export const SUPABASE_CA = new URL("../certs/supabase-root-2021.crt", import.meta.url);

export const MAX_TOOL_CALLS = 8;
export const MAX_COMPONENTS = 6;
export const MAX_RESULT_ROWS = 200;

export const LIMITS = {
  connectBytes: 16 * 1024,
  askBytes: 2 * 1024 * 1024,
  compareBytes: 10 * 1024 * 1024,
  askMessages: 40,
  concurrentAsks: 4,
  concurrentEstimates: 2,
  concurrentCompares: 1,
} as const;

export const SIMILARITY = {
  dims: 256,
  maxSampleRows: 1000,
  maxHashes: 100_000,
  batchRows: 16,
  matmulRows: 128,
  loadBatch: 10_000,
  // EmbeddingGemma cut-offs from alpaca-gpt4 against the seller's alpaca split: a shared prompt with a rewritten
  // answer scores a median 0.93 (5th percentile 0.84); an unrelated row's best match scores a median 0.74.
  nearDuplicate: 0.88,
  related: 0.8,
  histogramFrom: 0.5,
  histogramStep: 0.05,
} as const;
