import type { ServerResponse } from "node:http";
import { convertToModelMessages, isStepCount, pipeUIMessageStreamToResponse, streamText, toUIMessageStream, type UIMessage } from "ai";
import { displayTools, isComponent } from "./display.ts";
import { callSettings, type ModelInfo } from "./models.ts";
import { systemPrompt } from "./prompt.ts";
import type { Connection } from "./room.ts";
import { MAX_COMPONENTS, MAX_TOOL_CALLS } from "./settings.ts";
import { dropPlanning, normalizeStream, stripMarkers } from "./style.ts";
import { Ledger, measurementTools } from "./tools.ts";

const MAX_OUTPUT_TOKENS = 4096;

/** One question in, a streamed answer of prose and components out, in the same format as the seller-hosted Ask. */
export async function answer(
  connection: Connection,
  messages: UIMessage[],
  lastSeq: number,
  model: ModelInfo,
  response: ServerResponse,
  signal: AbortSignal,
): Promise<void> {
  // Numbering continues after the highest seq the page already shows, so citations stay unique across turns.
  const ledger = new Ledger(lastSeq);
  const tools = { ...measurementTools(connection, ledger, signal), ...displayTools(connection.dataset, ledger) };

  const result = streamText({
    // At high effort the closed GPT models can take twice as long to give the same answer.
    ...callSettings(model, { effort: model.enclave ? "high" : "medium", maxOutputTokens: MAX_OUTPUT_TOKENS }),
    system: systemPrompt(connection.dataset),
    // A stopped answer can leave a tool call without its result; the model API rejects such a history.
    messages: await convertToModelMessages(messages, { ignoreIncompleteToolCalls: true }),
    tools,
    stopWhen: isStepCount(MAX_TOOL_CALLS + MAX_COMPONENTS + 2),
    abortSignal: signal,
    // The default handler prints the error, and its fields can quote the question or rows; nothing is logged here.
    onError: () => {},
  });

  // Only the page's copy is rewritten: Claude can refuse to continue from a turn that differs from what it wrote.
  // Markers go first, turning a kept 【#1】 or 【1】 into [#1]; normalizing then collapses the spaces they leave.
  const plain = result.stream.pipeThrough(dropPlanning(isComponent)).pipeThrough(stripMarkers()).pipeThrough(normalizeStream());

  const stream = toUIMessageStream({
    stream: plain,
    tools,
    originalMessages: messages,
    sendReasoning: false,
    // The page names the model beside each answer, because the buyer can change it between questions.
    messageMetadata: ({ part }) => {
      if (part.type === "start") return { model: model.name };
      return part.type === "finish" && part.finishReason === "content-filter" ? { refused: true } : undefined;
    },
    // The page shows this sentence; the underlying error can carry request details, so it stays inside.
    onError: () => "The answer stopped because of an error. Ask again in a moment.",
  });
  await pipeUIMessageStreamToResponse({ response, stream });
}
