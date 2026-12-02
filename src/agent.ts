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

/** The highest seq the client already shows, so new results do not reuse a number an earlier answer cites. */
function lastSeq(messages: UIMessage[]): number {
  let last = 0;
  for (const message of messages) {
    for (const part of message.parts) {
      const output = (part as { output?: unknown }).output;
      const seq = typeof output === "object" && output !== null ? (output as { seq?: unknown }).seq : undefined;
      if (typeof seq === "number" && Number.isInteger(seq)) last = Math.max(last, seq);
    }
  }
  return last;
}

/** One question in, a streamed answer of prose and components out, in the same format as the seller-hosted Ask. */
export async function answer(connection: Connection, messages: UIMessage[], response: ServerResponse): Promise<void> {
  const ledger = new Ledger(lastSeq(messages));
  const tools = { ...measurementTools(connection, ledger), ...displayTools(connection.dataset, ledger) };

  const result = streamText({
    model: tinfoil(INFERENCE.agentModel),
    system: systemPrompt(connection.dataset),
    // A stopped answer can leave a tool call without its result; the model API rejects such a history.
    messages: await convertToModelMessages(messages, { ignoreIncompleteToolCalls: true }),
    tools,
    stopWhen: isStepCount(MAX_TOOL_CALLS + MAX_COMPONENTS + 2),
    maxOutputTokens: MAX_OUTPUT_TOKENS,
    providerOptions: effort("high"),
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
