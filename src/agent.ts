import type { ServerResponse } from "node:http";
import { convertToModelMessages, isStepCount, pipeUIMessageStreamToResponse, streamText, toUIMessageStream, type UIMessage } from "ai";
import { displayTools, isComponent } from "./display.ts";
import { effort, tinfoil } from "./models.ts";
import { systemPrompt } from "./prompt.ts";
import type { Connection } from "./room.ts";
import { INFERENCE, MAX_COMPONENTS, MAX_TOOL_CALLS } from "./settings.ts";
import { dropPlanning, normalizeStream, stripMarkers } from "./style.ts";
import { Ledger, measurementTools } from "./tools.ts";

const MAX_OUTPUT_TOKENS = 4096;

/** One question in, a streamed answer of prose and components out, in the same format as the seller-hosted Ask. */
export async function answer(
  connection: Connection,
  messages: UIMessage[],
  lastSeq: number,
  response: ServerResponse,
  signal: AbortSignal,
): Promise<void> {
  // Numbering continues after the highest seq the page already shows, so citations stay unique across turns.
  const ledger = new Ledger(lastSeq);
  const tools = { ...measurementTools(connection, ledger, signal), ...displayTools(connection.dataset, ledger) };

  const result = streamText({
    model: tinfoil(INFERENCE.agentModel),
    system: systemPrompt(connection.dataset),
    // A stopped answer can leave a tool call without its result; the model API rejects such a history.
    messages: await convertToModelMessages(messages, { ignoreIncompleteToolCalls: true }),
    tools,
    stopWhen: isStepCount(MAX_TOOL_CALLS + MAX_COMPONENTS + 2),
    maxOutputTokens: MAX_OUTPUT_TOKENS,
    providerOptions: effort("high"),
    abortSignal: signal,
    // The default handler prints the error, and its fields can quote the question or rows; nothing is logged here.
    onError: () => {},
    // Markers go before normalizing, which then collapses the spaces they leave and turns a kept 【#1】 into [#1].
    experimental_transform: [() => dropPlanning(isComponent), () => stripMarkers(), () => normalizeStream()],
  });

  const stream = toUIMessageStream({
    stream: result.stream,
    tools,
    originalMessages: messages,
    sendReasoning: false,
    // The page shows this sentence; the underlying error can carry request details, so it stays inside.
    onError: () => "The answer stopped because of an error. Ask again in a moment.",
  });
  await pipeUIMessageStreamToResponse({ response, stream });
}
