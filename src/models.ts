import { randomBytes } from "node:crypto";
import { createOpenAICompatible } from "@ai-sdk/openai-compatible";
import { SecureClient } from "tinfoil";
import { INFERENCE } from "./settings.ts";

// The enclave host is pinned, so the egress allowlist can name it; the SDK verifies its attestation before any prompt
// leaves this enclave and encrypts every body to the verified key. A fresh cache secret per boot also keeps the SDK
// from writing one under the read-only home directory.
const client = new SecureClient({
  enclaveURL: INFERENCE.enclaveURL,
  configRepo: INFERENCE.configRepo,
  userCacheSecret: randomBytes(32).toString("hex"),
});

export const tinfoil = createOpenAICompatible({
  name: "tinfoil",
  baseURL: INFERENCE.baseURL,
  apiKey: process.env.TINFOIL_API_KEY ?? "",
  fetch: client.fetch,
  supportsStructuredOutputs: true,
});

export const effort = (reasoningEffort: "low" | "medium" | "high") => ({ tinfoil: { reasoningEffort } });

export type InferenceCheck = {
  verified: boolean;
  repo: string;
  host: string | null;
  release_tag: string | null;
  release_digest: string | null;
  measurement: string | null;
};

/**
 * What this enclave verified about the model's enclave, read on every call: ready() is cached until the SDK re-attests
 * after a key rotation, so the page always sees the release the prompts go to now.
 */
export async function verifyInference(): Promise<InferenceCheck> {
  const ready = await client.ready().then(
    () => true,
    () => false,
  );
  const doc = client.getVerificationDocument();
  return {
    verified: ready && doc.securityVerified,
    repo: INFERENCE.configRepo,
    host: (ready && doc.enclaveHost) || null,
    release_tag: (ready && doc.releaseTag) || null,
    release_digest: (ready && doc.releaseDigest) || null,
    measurement: (ready && doc.enclaveFingerprint) || null,
  };
}
