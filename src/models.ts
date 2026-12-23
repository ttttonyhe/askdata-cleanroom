// The models a buyer can pick for an agent, and this enclave's check of the enclave that runs the open one.
import { randomBytes } from "node:crypto";
import { createAnthropic, type AnthropicLanguageModelOptions } from "@ai-sdk/anthropic";
import { createOpenAI, type OpenAILanguageModelResponsesOptions } from "@ai-sdk/openai";
import { createOpenAICompatible } from "@ai-sdk/openai-compatible";
import { generateText, Output } from "ai";
import { EnclaveHTTPClient, type MeasurementJSON } from "tinfoil";
import type { z } from "zod";
import { shared } from "./helpers.ts";

const ROUTER = { host: "inference.tinfoil.sh", repo: "tinfoilsh/confidential-model-router" };
// Closed models run outside any enclave, behind one gateway that speaks OpenAI's Responses API and Anthropic's Messages
// API. Their providers are trusted, not attested.
const GATEWAY = "https://discovery-api.intern-ai.org.cn/v1";
const gatewayKey = process.env.MODEL_GATEWAY_KEY ?? "";

/** What a page shows for one model. Only the one in an enclave can be attested. */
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

const closed = (maker: ModelInfo["maker"], tier: ModelInfo["tier"], id: string, name: string): ModelInfo => ({
  id,
  name,
  maker,
  tier,
  enclave: false,
  endpoint: new URL(GATEWAY).host,
});

/** The open model in Tinfoil's enclave. It is the default, and the only one that reads rows which no buyer may see. */
export const ENCLAVE_MODEL: ModelInfo = {
  id: "gpt-oss-120b",
  name: "gpt-oss-120b",
  maker: "OpenAI",
  tier: null,
  enclave: true,
  endpoint: ROUTER.host,
};

export const MODELS: readonly ModelInfo[] = [
  ENCLAVE_MODEL,
  ...(gatewayKey
    ? [
        closed("Anthropic", "flagship", "claude-fable-5-2", "Claude Fable 5.2"),
        closed("Anthropic", "advanced", "claude-opus-5-5", "Claude Opus 5.5"),
        closed("Anthropic", "everyday", "claude-sonnet-5-5", "Claude Sonnet 5.5"),
        closed("Anthropic", "light", "claude-haiku-5-5", "Claude Haiku 5.5"),
        closed("OpenAI", "flagship", "gpt-6.3-astra-azure", "GPT-6.3 Astra"),
        closed("OpenAI", "advanced", "gpt-6.2-sol-azure", "GPT-6.2 Sol"),
        closed("OpenAI", "everyday", "gpt-6.1-terra-azure", "GPT-6.1 Terra"),
        closed("OpenAI", "light", "gpt-6-luna-azure", "GPT-6 Luna"),
      ]
    : []),
];

export const modelById = (id: string): ModelInfo | undefined => MODELS.find((model) => model.id === id);

const client = shared(() =>
  EnclaveHTTPClient.create(
    ROUTER.host,
    // Tinfoil owns this name on GitHub and in its own registry, and is moving its releases from the first to the second.
    { kind: "eitherPin", repo: ROUTER.repo, project: ROUTER.repo },
    { transport: { kind: "ehbp" }, signal: AbortSignal.timeout(15_000) },
  ),
);

/** The router's client with the report of its check, which has passed before a prompt goes out encrypted to the proven key. */
async function router() {
  const enclave = await client();
  return { enclave, report: await enclave.ensureVerified({ signal: AbortSignal.timeout(15_000) }) };
}

// The router keeps one prompt cache per secret, so nobody else's requests can time what was asked here.
const cacheSecret = randomBytes(32).toString("hex");

const tinfoil = createOpenAICompatible({
  name: "tinfoil",
  baseURL: `https://${ROUTER.host}/v1/`,
  apiKey: process.env.TINFOIL_API_KEY ?? "",
  fetch: async (input, init) => (await router()).enclave.fetch(input, init),
  transformRequestBody: (body) => ({ ...body, user_cache_secret: cacheSecret }),
  supportsStructuredOutputs: true,
});

// A redirect would carry the prompt, and Anthropic's key header, to a host nobody chose.
const direct: typeof fetch = (input, init) => fetch(input, { ...init, redirect: "error" });
const openai = createOpenAI({ baseURL: GATEWAY, apiKey: gatewayKey, fetch: direct });
const anthropic = createAnthropic({ baseURL: GATEWAY, apiKey: gatewayKey, fetch: direct });

// Thinking counts toward the output limit, and closed models can think past a limit sized for gpt-oss.
const CLOSED_OUTPUT_TOKENS = 16_000;

type Wanted = { effort: "low" | "medium" | "high"; maxOutputTokens: number };
type CallSettings = Required<Pick<Parameters<typeof generateText>[0], "model" | "maxOutputTokens" | "providerOptions">>;

/** The AI SDK settings that reach one model. The wanted output limit is for the enclave's own. */
export function callSettings({ id, maker, enclave }: ModelInfo, { effort, maxOutputTokens }: Wanted): CallSettings {
  if (enclave) return { model: tinfoil(id), maxOutputTokens, providerOptions: { tinfoil: { reasoningEffort: effort } } };
  if (maker === "Anthropic") {
    const options = { thinking: { type: "adaptive" }, effort } satisfies AnthropicLanguageModelOptions;
    return { model: anthropic(id), maxOutputTokens: CLOSED_OUTPUT_TOKENS, providerOptions: { anthropic: options } };
  }
  // Nothing is stored at the provider, so the SDK carries each step's reasoning to the next one, encrypted.
  const options = { reasoningEffort: effort, store: false } satisfies OpenAILanguageModelResponsesOptions;
  return { model: openai(id), maxOutputTokens: CLOSED_OUTPUT_TOKENS, providerOptions: { openai: options } };
}

type Task<T> = { system?: string; prompt: string; schema: z.ZodType<T>; temperature?: number; maxOutputTokens: number; signal: AbortSignal };

/** Has the enclave's own model fill in a schema within a minute. Work on rows goes here, whichever model the buyer picked. */
export async function fillIn<T>({ schema, signal, maxOutputTokens, ...rest }: Task<T>): Promise<T> {
  const { output } = await generateText({
    ...callSettings(ENCLAVE_MODEL, { effort: "low", maxOutputTokens }),
    ...rest,
    output: Output.object({ schema }),
    abortSignal: AbortSignal.any([signal, AbortSignal.timeout(60_000)]),
  });
  return output;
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
 * What this enclave verified about the model's enclave. The SDK keeps a passed check until it expires or the router's
 * key changes, so asking again is cheap and always describes the release that prompts go to now.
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
    repo: ROUTER.repo,
    host: report && ROUTER.host,
    release_tag: facts?.code_tag ?? null,
    release_digest: facts?.code_digest ?? null,
    code_measurement: launch(facts?.code_measurement),
    measurement: launch(facts?.enclave_measurement),
    // The SDK seals to the post-quantum key when the enclave has one.
    encryption_key: keys?.hpkePQPublicKey ?? keys?.hpkePublicKey ?? null,
  };
}
