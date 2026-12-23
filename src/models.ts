import { randomBytes } from "node:crypto";
import { createAnthropic, type AnthropicLanguageModelOptions } from "@ai-sdk/anthropic";
import { createOpenAI, type OpenAILanguageModelResponsesOptions } from "@ai-sdk/openai";
import { createOpenAICompatible } from "@ai-sdk/openai-compatible";
import type { generateText } from "ai";
import { EnclaveHTTPClient, type MeasurementJSON, type VerificationReport } from "tinfoil";
import { GATEWAY_URL, INFERENCE } from "./settings.ts";

const ATTESTATION_MS = 15_000;

let opening: Promise<EnclaveHTTPClient> | null = null;

/**
 * The client of the model router with the report of its check, which passed before a prompt can go out. The host is
 * pinned, so the egress allowlist can name it, and the SDK encrypts every body to the key that the check proved.
 */
async function router(): Promise<{ client: EnclaveHTTPClient; report: VerificationReport }> {
  const signal = AbortSignal.timeout(ATTESTATION_MS);
  // A failed opening leaves no client behind, so the next call opens one.
  opening ??= EnclaveHTTPClient.create(
    INFERENCE.host,
    // Tinfoil owns this name on GitHub and in its own registry, and is moving its releases from the first to the second.
    { kind: "eitherPin", repo: INFERENCE.configRepo, project: INFERENCE.configRepo },
    { transport: { kind: "ehbp" }, signal },
  ).catch((error: unknown) => {
    opening = null;
    throw error;
  });

  const client = await opening;
  return { client, report: await client.ensureVerified({ signal }) };
}

// The router keeps one prompt cache per secret, so nobody else's requests can time what was asked here.
const cacheSecret = randomBytes(32).toString("hex");

export const tinfoil = createOpenAICompatible({
  name: "tinfoil",
  baseURL: INFERENCE.baseURL,
  apiKey: process.env.TINFOIL_API_KEY ?? "",
  fetch: async (input, init) => (await router()).client.fetch(input, init),
  transformRequestBody: (body) => ({ ...body, user_cache_secret: cacheSecret }),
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
  { id: INFERENCE.agentModel, name: INFERENCE.agentModel, maker: "OpenAI", tier: null, enclave: true, endpoint: INFERENCE.host },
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

const launch = (measured?: MeasurementJSON) => (measured?.platform === "sev-snp" && measured.launch) || null;

/**
 * What this enclave verified about the model's enclave, read on every call: the check is cached until it expires or the
 * router's key changes, so the page always sees the release the prompts go to now.
 */
export async function verifyInference(): Promise<InferenceCheck> {
  const report = await router().then(
    (checked) => checked.report,
    () => null,
  );
  const facts = report?.toJSON().verified_facts;
  const keys = report?.verifiedFacts;
  return {
    verified: report !== null,
    repo: INFERENCE.configRepo,
    host: report && INFERENCE.host,
    release_tag: facts?.code_tag ?? null,
    release_digest: facts?.code_digest ?? null,
    code_measurement: launch(facts?.code_measurement),
    measurement: launch(facts?.enclave_measurement),
    // The SDK seals to the post-quantum key when the enclave has one.
    encryption_key: keys?.hpkePQPublicKey ?? keys?.hpkePublicKey ?? null,
  };
}
