import { randomBytes } from "node:crypto";
import { createAnthropic, type AnthropicLanguageModelOptions } from "@ai-sdk/anthropic";
import { createOpenAI, type OpenAILanguageModelResponsesOptions } from "@ai-sdk/openai";
import { createOpenAICompatible } from "@ai-sdk/openai-compatible";
import type { generateText } from "ai";
import { SecureClient } from "tinfoil";
import { GATEWAY_URL, INFERENCE } from "./settings.ts";

const HOST = new URL(INFERENCE.enclaveURL).host;

const ATTESTATION_MS = 15_000;

/** Refuses any router but the pinned one on every check, including the one the SDK runs after a key rotation. */
class Router extends SecureClient {
  override async ready(): Promise<void> {
    // The SDK asks for the attestation without a deadline and ignores a caller's abort signal until it has one.
    const expiry = Promise.withResolvers<never>();
    const timer = setTimeout(() => expiry.reject(new Error("the router's attestation timed out")), ATTESTATION_MS);
    await Promise.race([super.ready(), expiry.promise]).finally(() => clearTimeout(timer));

    const doc = this.getVerificationDocument();
    if (doc.securityVerified && doc.configRepo === INFERENCE.configRepo && doc.enclaveHost === HOST && doc.hpkePublicKey) return;
    this.reset();
    throw new Error("the inference router is not the pinned one");
  }
}

// The enclave host is pinned, so the egress allowlist can name it; the SDK verifies its attestation before any prompt
// leaves this enclave and encrypts every body to the verified key. A fresh cache secret per boot also keeps the SDK
// from writing one under the read-only home directory.
const client = new Router({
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

type Effort = "low" | "medium" | "high";

export const effort = (reasoningEffort: Effort) => ({ tinfoil: { reasoningEffort } });

const gatewayKey = process.env.MODEL_GATEWAY_KEY ?? "";

// A redirect would carry the prompt, and Anthropic's key header, to a host nobody chose.
const direct: typeof fetch = (input, init) => fetch(input, { ...init, redirect: "error" });

const openai = createOpenAI({ baseURL: GATEWAY_URL, apiKey: gatewayKey, fetch: direct });
const anthropic = createAnthropic({ baseURL: GATEWAY_URL, apiKey: gatewayKey, fetch: direct });

/** What a page shows for one agent model. Only the model in an enclave can be attested. */
export type ModelInfo = {
  id: string;
  name: string;
  maker: "Anthropic" | "OpenAI";
  /** Its place in the maker's lineup, and in the pages' table of closed models. */
  tier: "flagship" | "advanced" | "everyday" | "light" | null;
  enclave: boolean;
  /** Where the room sends its prompts. */
  endpoint: string;
};

const outside = (maker: ModelInfo["maker"], tier: NonNullable<ModelInfo["tier"]>, id: string, name: string): ModelInfo => ({
  id,
  name,
  maker,
  tier,
  enclave: false,
  endpoint: new URL(GATEWAY_URL).host,
});

/** The models a buyer may pick for the agent, the default first. Without the gateway's key only the enclave's own is offered. */
export const MODELS: readonly ModelInfo[] = [
  { id: INFERENCE.agentModel, name: INFERENCE.agentModel, maker: "OpenAI", tier: null, enclave: true, endpoint: HOST },
  ...(gatewayKey
    ? [
        outside("Anthropic", "flagship", "claude-fable-5-2", "Claude Fable 5.2"),
        outside("Anthropic", "advanced", "claude-opus-5-5", "Claude Opus 5.5"),
        outside("Anthropic", "everyday", "claude-sonnet-5-5", "Claude Sonnet 5.5"),
        outside("Anthropic", "light", "claude-haiku-5-5", "Claude Haiku 5.5"),
        outside("OpenAI", "flagship", "gpt-6.3-astra-azure", "GPT-6.3 Astra"),
        outside("OpenAI", "advanced", "gpt-6.2-sol-azure", "GPT-6.2 Sol"),
        outside("OpenAI", "everyday", "gpt-6.1-terra-azure", "GPT-6.1 Terra"),
        outside("OpenAI", "light", "gpt-6-luna-azure", "GPT-6 Luna"),
      ]
    : []),
];

// Thinking counts toward the output limit, and closed models can think past a limit sized for gpt-oss.
const CLOSED_OUTPUT_TOKENS = 16_000;

type CallSettings = Required<Pick<Parameters<typeof generateText>[0], "model" | "maxOutputTokens" | "providerOptions">>;

/** The generateText and streamText settings that reach one model; the output limit is for the enclave's own. */
export function callSettings(info: ModelInfo, wanted: { effort: Effort; maxOutputTokens: number }): CallSettings {
  if (info.enclave) return { model: tinfoil(info.id), maxOutputTokens: wanted.maxOutputTokens, providerOptions: effort(wanted.effort) };
  const maxOutputTokens = CLOSED_OUTPUT_TOKENS;
  if (info.maker === "Anthropic") {
    const options = { thinking: { type: "adaptive" }, effort: wanted.effort } satisfies AnthropicLanguageModelOptions;
    return { model: anthropic(info.id), maxOutputTokens, providerOptions: { anthropic: options } };
  }
  // Nothing is stored at the provider, so the SDK carries each step's reasoning to the next one, encrypted.
  const options = { reasoningEffort: wanted.effort, store: false } satisfies OpenAILanguageModelResponsesOptions;
  return { model: openai(info.id), maxOutputTokens, providerOptions: { openai: options } };
}

export type InferenceCheck = {
  verified: boolean;
  repo: string;
  host: string | null;
  release_tag: string | null;
  release_digest: string | null;
  code_measurement: string | null;
  measurement: string | null;
  encryption_key: string | null;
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
    code_measurement: (ready && doc.codeFingerprint) || null,
    measurement: (ready && doc.enclaveFingerprint) || null,
    encryption_key: (ready && doc.hpkePublicKey) || null,
  };
}
