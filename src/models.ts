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

let check: Promise<InferenceCheck> | undefined;

/** What this enclave verified about the model's enclave, so the page can show it next to its own attestation. */
export function verifyInference(): Promise<InferenceCheck> {
  check ??= client.ready().then(
    () => {
      const doc = client.getVerificationDocument();
      return {
        verified: doc?.securityVerified === true,
        repo: INFERENCE.configRepo,
        host: doc?.enclaveHost ?? null,
        release_tag: doc?.releaseTag ?? null,
        release_digest: doc?.releaseDigest ?? null,
        measurement: doc?.enclaveFingerprint ?? null,
      };
    },
    () => {
      check = undefined;
      return { verified: false, repo: INFERENCE.configRepo, host: null, release_tag: null, release_digest: null, measurement: null };
    },
  );
  return check;
}
