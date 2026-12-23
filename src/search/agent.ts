// The agent that answers a buyer. It reasons with the model the buyer picked, and it knows sellers' rows only through
// tools whose counts follow the release rule in rows.ts.
import { readFileSync } from "node:fs";
import { generateText, tool, ToolChoiceViolationError, type ModelMessage, type ToolSet } from "ai";
import { parse } from "yaml";
import { z } from "zod";
import { check } from "../helpers.ts";
import { callSettings, verifyInference, type InferenceCheck, type ModelInfo } from "../models.ts";
import { plainText } from "../text.ts";
import { find, hitOf, type Catalog, type Hit, type Listing } from "./catalog.ts";
import { fraction, overlap, readText, WITHHELD, type Column, type Overlap } from "./rows.ts";

// SKILL.md holds the instructions, the budget and the shape of every answer, so the image measures them. A file that
// does not fit this code stops the build.
const Shape = z.record(z.string(), z.unknown()).transform((shape) => z.fromJSONSchema(shape));
const Limit = z.object({ default: z.int().positive() }).transform((limit) => limit.default);
const Skill = z.object({
  spec: z.literal("taskspec/2.0"),
  harness: z.object({
    default: z.literal("tinfoil"),
    reasoning_effort: z.enum(["low", "medium", "high"]),
    tool_choice: z.enum(["auto", "required"]),
    max_output_tokens: z.int().positive(),
  }),
  budget: z.object({ wall_clock_s: Limit, model_turns: Limit, tool_calls: Limit }),
  tools: z.tuple([z.literal("search_catalog"), z.literal("read_dataset"), z.literal("count_rows"), z.literal("submit_answer")]),
  output: Shape,
  inspection: z.object({
    tools: z.tuple([z.literal("compare_sample"), z.literal("count_rows"), z.literal("submit_answer")]),
    instructions: z.string().min(1),
    file_only_question: z.string().min(1),
    output: Shape,
  }),
});

const [, header = "", instructions = ""] =
  /^---\n([\s\S]*?)\n---\n([\s\S]*)$/.exec(readFileSync(new URL("./SKILL.md", import.meta.url), "utf8")) ?? [];
const skill = Skill.parse(parse(header));

type Output = Record<string, unknown> & { error?: string };
type Tool = { description: string; input: z.ZodType; run: (input: unknown) => Promise<Output> };

const define = <T>(description: string, input: z.ZodType<T>, run: (input: T) => Output | Promise<Output>): Tool => ({
  description,
  input,
  run: async (value) => run(input.parse(value)),
});

/** The tool that ends a conversation. While `run` returns an error, the agent has something to fix. */
const submission = <T>(shape: z.ZodType, run: (answer: T) => Output): Tool =>
  define("Submit the final answer once the searches and counts are done. Returns an error to fix if a check fails.", shape as z.ZodType<T>, run);

const Id = z.string().max(256);
const Terms = z.array(z.string().min(1).max(60)).min(1).max(4);
type Counts = { term: string; matchingRows: string }[];

const countTerms = (column: Column, terms: string[]): Promise<Counts> =>
  Promise.all(
    terms.map(async (term) => {
      const words = readText(term, 60);
      check(words);
      const count = await column.count((row) => row.includes(words));
      return { term: words, matchingRows: fraction(count, column.values.size) };
    }),
  );

const sizeOf = (column: Column | undefined): string | number => (column ? (column.distinct ?? WITHHELD) : "none");

type Answer = { summary: string; results: { id: string; reason: string; evidence: string[] }[] };

/** Searches the public index for a buyer and ranks what fits. */
export function searchIndex({ listings, rows }: Catalog, query: string, model: ModelInfo, signal: AbortSignal) {
  const evidence: Evidence[] = [];
  const dataset = (id: string) => {
    const listing = listings.find((item) => item.id === id);
    check(listing);
    return { listing, column: rows.get(id) };
  };

  const tools = {
    search_catalog: define(
      "Search the public index for datasets whose title, supplier or description contains the keywords. Best matches first.",
      z.strictObject({ query: z.string().max(200).describe("A few English keywords."), limit: z.number().int().min(1).max(10).default(8) }),
      async ({ query: words, limit }) => {
        const found = await find(listings, words);
        const datasets = found.slice(0, limit).map((listing) => ({ ...hitOf(listing, rows), description: listing.description.slice(0, 280) }));
        return { matches: found.length, datasets };
      },
    ),
    read_dataset: define(
      "Read one dataset: its description and how many distinct approved rows the seller lets the room measure.",
      z.strictObject({ id: Id }),
      ({ id }) => {
        const { listing, column } = dataset(id);
        return { ...listing, approvedRows: sizeOf(column) };
      },
    ),
    count_rows: define(
      "For each term separately, count the distinct approved rows of one dataset that contain it, ignoring case. " +
        "A count comes back withheld when fewer than five of the rows the buyer cannot read are on either side of it.",
      z.strictObject({ id: Id, terms: Terms }),
      async ({ id, terms }) => {
        const { column } = dataset(id);
        return column ? { id, counts: await countTerms(column, terms) } : { id, error: "This dataset has no approved rows." };
      },
    ),
    submit_answer: submission<Answer>(skill.output, (submitted) => {
      // The checks read what the buyer would read.
      const answer: Answer = {
        summary: plainText(submitted.summary),
        results: submitted.results.map(({ id, reason, evidence: refs }) => ({ id, reason: plainText(reason), evidence: [...new Set(refs)] })),
      };
      const problems = unsupported(answer, evidence, query);
      if (problems.length) return { error: problems.slice(0, 6).join(" ") };
      return { answer: { ...answer, results: answer.results.map((result) => ({ ...hitOf(dataset(result.id).listing, rows), ...result })) } };
    }),
  };
  const system = `${instructions.trim()}\n\nWrite the summary and every reason in ${languageOf(query)}.`;
  return converse({ system, prompt: query, tools, evidence, model, signal });
}

/** What keeps an answer from the buyer: blank texts, unknown datasets, missing citations and numbers that no cited result has. */
function unsupported(answer: Answer, evidence: Evidence[], query: string): string[] {
  const searches = evidence.filter(({ tool: name, output }) => name === "search_catalog" && !output.error);
  if (!searches.length) return ["Search the catalog before calling submit_answer."];

  const found = new Set(searches.flatMap(({ output }) => (output.datasets as Hit[]).map(({ id }) => id)));
  // The buyer's own numbers and the count of results are no claims about data.
  const told = numbersIn(`${query} ${answer.results.length}`);
  const problems = answer.summary ? [] : ["The summary is blank."];
  for (const [i, { id, reason, evidence: refs }] of answer.results.entries()) {
    if (!found.delete(id)) {
      problems.push(`results[${i}].id is not a dataset a search returned, or repeats one.`);
      continue;
    }
    if (!reason) problems.push(`results[${i}].reason is blank.`);
    const cited = refs.map((ref) => statementOn(id, evidence.find((entry) => entry.ref === ref)));
    if (cited.includes(null)) {
      problems.push(`results[${i}].evidence must cite successful tools for this dataset.`);
      continue;
    }
    const carried = numbersIn([query, ...cited].join(" "));
    carried.forEach((number) => told.add(number));
    for (const number of numbersIn(reason).difference(carried)) problems.push(`results[${i}].reason's ${number} is not in its cited evidence.`);
  }
  for (const number of numbersIn(answer.summary).difference(told)) problems.push(`The summary's ${number} is missing from the cited results.`);
  return problems;
}

/** What one tool result says about one dataset. Ids, search terms and the other hits are no evidence for it. */
function statementOn(id: string, entry: Evidence | undefined): string | null {
  if (!entry || entry.output.error) return null;
  const { tool: name, output } = entry;
  const item: Output | undefined = name === "search_catalog" ? (output.datasets as Hit[]).find((hit) => hit.id === id) : output;
  if (item?.id !== id) return null;
  if (name === "count_rows") return (item.counts as Counts).map(({ matchingRows }) => matchingRows).join(" ");
  return [item.title, item.supplier, item.description, item.approvedRows].join(" ");
}

type Inspection = {
  listing: Listing;
  column: Column | undefined;
  question: string;
  history: { question: string; answer: string }[];
  sample: Column | null;
  model: ModelInfo;
  signal: AbortSignal;
};

/** Answers a question about one dataset, and compares the buyer's own rows with it if they attached some. */
export async function inspectDataset({ listing, column, question, history, sample, model, signal }: Inspection) {
  const evidence: Evidence[] = [];
  const { title, supplier, description } = listing;
  const facts = { title, supplier, description, approvedRows: sizeOf(column), hasSample: Boolean(sample) };
  const mustCount = Boolean(column) && asksForCounts(question);
  let comparison: Overlap | undefined;

  const tools: Record<string, Tool> = {};
  if (column && sample)
    tools.compare_sample = define(
      "Measure exact and approximate text overlap between the attached buyer column and approved seller rows. No arguments.",
      z.strictObject({}),
      async () => {
        comparison ??= await overlap(sample, column);
        return { ...comparison, exact: comparison.exact ?? WITHHELD, approximate: comparison.approximate ?? WITHHELD };
      },
    );
  if (column)
    tools.count_rows = define(
      sample
        ? "Count each keyword in both the attached buyer sample and approved seller rows, with separate denominators."
        : "Count each keyword in the distinct approved seller rows. Small counts are withheld.",
      z.strictObject({ terms: Terms }),
      async ({ terms }) => ({
        sellerCounts: await countTerms(column, terms),
        // The agent never reads the sample, so its counts follow the same rule.
        ...(sample && { buyerCounts: await countTerms(sample, terms) }),
      }),
    );
  tools.submit_answer = submission<{ answer: string }>(skill.inspection.output, (submitted) => {
    const counts = evidence.flatMap(({ output }) => [output.sellerCounts, output.buyerCounts] as (Counts | undefined)[]).flatMap((terms) => terms ?? []);
    if (sample && !comparison) return { error: "Call compare_sample with {} before answering about the attachment." };
    if (mustCount && !counts.length) return { error: "The buyer also asked about keyword frequency. Call count_rows before answering." };

    const answer = plainText(submitted.answer);
    // The page sends the answer back with the next question, where the room holds it to the same limit.
    if (readText(answer, 1_200) === null) return { error: "The answer must have between 1 and 1,200 characters." };
    const carried = numbersIn([question, JSON.stringify({ facts, comparison }), ...counts.map(({ matchingRows }) => matchingRows)].join(" "));
    const [number] = numbersIn(answer).difference(carried);
    if (number) return { error: `Use only current evidence. Unsupported number: ${number}.` };
    return { answer, ...(comparison && { comparison }) };
  });

  const asked = question || skill.inspection.file_only_question;
  const system = [
    skill.inspection.instructions,
    mustCount && "Call count_rows for the requested keyword(s) and report those results, even when also comparing overlap.",
    `Respond in ${languageOf(question || history.at(-1)?.question || asked)}.`,
  ];
  const prompt = JSON.stringify({ facts, history, question: asked });
  const report = await converse({ system: system.filter(Boolean).join("\n"), prompt, tools, evidence, model, signal });
  return report.error ? { ...report, evidence: [] } : report;
}

type Evidence = { ref: string; tool: string; input: unknown; output: Output };
type Conversation = { system: string; prompt: string; tools: Record<string, Tool>; evidence: Evidence[]; model: ModelInfo; signal: AbortSignal };

type Reply = Pick<Awaited<ReturnType<typeof generateText>>, "toolCalls" | "responseMessages" | "finishReason">;

// What a model said that was made to call a tool and did not.
const NO_CALL: Reply = { toolCalls: [], responseMessages: [], finishReason: "other" };

/** Lets the model call tools until it submits an answer that passes its checks, or until its budget is spent. */
async function converse({ system, prompt, tools, evidence, model, signal }: Conversation) {
  const started = performance.now();
  const deadline = AbortSignal.timeout(skill.budget.wall_clock_s * 1000);
  const messages: ModelMessage[] = [{ role: "user", content: prompt }];
  // Without an execute function the SDK checks each call and hands it over, so the loop below can number the evidence.
  const declared: ToolSet = Object.fromEntries(
    Object.entries(tools).map(([name, { description, input }]) => [name, tool({ description, inputSchema: input })]),
  );
  let inference: InferenceCheck | null = null;
  let modelTurns = 0;
  let toolCalls = 0;
  const report = (result: Output) => ({
    ...result,
    evidence,
    model: model.id,
    inference,
    run: { turns: modelTurns, toolCalls, ms: Math.round(performance.now() - started) },
  });

  while (modelTurns < skill.budget.model_turns) {
    modelTurns += 1;
    let reply: Reply | null = null;
    try {
      reply = await generateText({
        ...callSettings(model, { effort: skill.harness.reasoning_effort, maxOutputTokens: skill.harness.max_output_tokens }),
        // Closed models refuse a forced call or stall on it, so they are reminded when a reply comes without one.
        toolChoice: model.enclave ? skill.harness.tool_choice : "auto",
        system,
        messages,
        tools: declared,
        abortSignal: AbortSignal.any([signal, deadline]),
      });
    } catch (error) {
      if (deadline.aborted) break;
      // Nothing of the error leaves the room, because it can quote a prompt.
      if (ToolChoiceViolationError.isInstance(error)) reply = NO_CALL;
    }
    // After a failed call too, or the page would go on showing the last proof.
    if (model.enclave && !signal.aborted) inference = await verifyInference();
    if (!reply || signal.aborted || inference?.verified === false) return report({ error: "model_unavailable" });
    if (reply.finishReason === "content-filter") return report({ error: "model_refused" });

    // The reply goes back whole, so the model keeps its own reasoning. The SDK has already answered invalid calls in it.
    messages.push(...reply.responseMessages);
    if (!reply.toolCalls.length) {
      messages.push({ role: "user", content: "Finish by calling submit_answer." });
      continue;
    }

    for (const { toolCallId, toolName, input, invalid } of reply.toolCalls) {
      if (signal.aborted) break;
      if (invalid) continue;
      const { run } = tools[toolName] as Tool;
      let output: Output;
      if (toolName === "submit_answer") {
        const alone = reply.toolCalls.length === 1;
        output = alone ? await run(input) : { error: "Read the tool results, then submit the answer in a separate turn." };
        if (!output.error) return report(output);
      } else if (toolCalls >= skill.budget.tool_calls) {
        output = { error: "The tool budget is spent. Call submit_answer." };
      } else {
        toolCalls += 1;
        const ref = `E${evidence.length + 1}`;
        const result = await run(input).catch((): Output => ({ error: "Invalid arguments or an unknown dataset id." }));
        evidence.push({ ref, tool: toolName, input, output: result });
        output = { evidence: ref, ...result };
      }
      messages.push({ role: "tool", content: [{ type: "tool-result", toolCallId, toolName, output: { type: "json", value: output as never } }] });
    }
  }
  return report({ error: "agent_budget" });
}

/** The numbers of a text by value, so that 45% matches an evidence of 45.0% and full-width digits cannot slip past. */
function numbersIn(text: string): Set<string> {
  const numbers = text.normalize("NFKC").match(/\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?/g) ?? [];
  return new Set(numbers.map((number) => String(Number(number.replaceAll(",", "")))));
}

/** Whether a question asks how often words occur, which a comparison alone does not answer. */
const asksForCounts = (question: string) =>
  /(?:多少|几条|几行|占比|频率).{0,24}(?:包含|提到|含有)\s*[\p{L}\p{N}"“「]/isu.test(question) ||
  /\b(?:how many|count|percentage|fraction|share)\b.{0,64}\b(?:mention|contain|include)\w*\s+\S/isu.test(question);

const SCRIPTS: [RegExp, string][] = [
  [/[\p{Script=Hiragana}\p{Script=Katakana}]/u, "Japanese"],
  [/\p{Script=Hangul}/u, "Korean"],
  [/\p{Script=Han}/u, "Chinese"],
  [/\p{Script=Cyrillic}/u, "Russian"],
  [/\p{Script=Arabic}/u, "Arabic"],
  [/^[\x20-\x7e\s]*$/, "English"],
];

/** gpt-oss drifts into other languages at low effort, so the script of a question names the language of its answer. */
const languageOf = (text: string): string => SCRIPTS.find(([script]) => script.test(text))?.[1] ?? "the language of the buyer's message";
