// The public-index search agent. It runs inside the room, reasons with the
// model the buyer picked, and reads seller data only through tools that apply
// the release rule in gate.mjs.
import { readFileSync } from 'node:fs';

import { generateText, jsonSchema, tool, ToolChoiceViolationError } from 'ai';
import { parse } from 'yaml';

import { plainText } from '../src/style.ts';
import { compareDistinct } from './comparison.mjs';
import {
  SUPPRESSED,
  approvedRows,
  disclosedSize,
  discloses,
  fraction,
  normalize,
  requireValid,
} from './gate.mjs';

const STOPWORDS = new Set(
  'a an and are as at be by data dataset datasets for from in into is of on or the to with'.split(
    ' ',
  ),
);

// gpt-oss drifts into other languages at low effort, so the runner names the
// answer's language from the query's script. Accented Latin is left to the model.
const SCRIPTS = [
  [/[\p{Script=Hiragana}\p{Script=Katakana}]/u, 'Japanese'],
  [/\p{Script=Hangul}/u, 'Korean'],
  [/\p{Script=Han}/u, 'Chinese'],
  [/\p{Script=Cyrillic}/u, 'Russian'],
  [/\p{Script=Arabic}/u, 'Arabic'],
];
function languageOf(text) {
  const match = SCRIPTS.find(([pattern]) => pattern.test(text));
  if (match) return match[1];
  return /^[\x20-\x7e\s]*$/.test(text)
    ? 'English'
    : "the language of the buyer's message";
}

const listing = (item) => ({
  id: item.id,
  title: item.title,
  supplier: item.supplier,
  description: item.description,
  approvedRows: Boolean(item.rows?.length),
});

// A comparison result cannot answer an explicit keyword-frequency question.
// Require a separate measurement on combined requests, even if the agent
// starts by addressing only the overlap part.
function requestsTermCounts(query) {
  return (
    /(?:多少|几条|几行|占比|频率).{0,24}(?:包含|提到|含有)\s*[\p{L}\p{N}"“「]/isu.test(
      query,
    ) ||
    /\b(?:how many|count|percentage|fraction|share)\b.{0,64}\b(?:mention|contain|include)\w*\s+\S/isu.test(
      query,
    )
  );
}

function countTerms(rows, terms) {
  requireValid(Array.isArray(terms) && terms.length >= 1 && terms.length <= 4);
  return terms.map((term) => {
    const needle = normalize(term, 60);
    const group = new Set([...rows.all].filter((row) => row.includes(needle)));
    return {
      term: needle,
      matchingRows: discloses(rows, group)
        ? fraction(group.size, rows.all.size)
        : SUPPRESSED,
    };
  });
}

// Each tool reads one run's view of the authorized catalog. Their outputs are
// what the model sees and what the buyer sees as evidence.
const TOOLS = {
  search_catalog: {
    description:
      'Search the public index for datasets whose title, supplier or description contains the keywords. Best matches first.',
    parameters: {
      type: 'object',
      additionalProperties: false,
      required: ['query'],
      properties: {
        query: {
          type: 'string',
          maxLength: 200,
          description: 'A few English keywords.',
        },
        limit: { type: 'integer', minimum: 1, maximum: 10 },
      },
    },
    run(view, { query, limit = 8 }) {
      requireValid(Number.isInteger(limit) && limit >= 1 && limit <= 10);
      const words = [
        ...new Set(
          normalize(query, 200, true).match(/[\p{L}\p{N}][\p{L}\p{N}+#]*/gu) ??
            [],
        ),
      ]
        .filter((word) => word.length > 1 && !STOPWORDS.has(word))
        .slice(0, 12);
      const ranked = [];
      for (const entry of view.entries) {
        let score = 0;
        for (const word of words) {
          const field = entry.fields.findIndex((text) => text.includes(word));
          score += [3, 2, 1][field] ?? 0;
        }
        if (score || !words.length) ranked.push({ score, entry });
      }
      ranked.sort(
        (a, b) =>
          b.score - a.score ||
          a.entry.item.title.localeCompare(b.entry.item.title),
      );
      return {
        matches: ranked.length,
        datasets: ranked.slice(0, limit).map(({ entry }) => ({
          ...listing(entry.item),
          description: entry.item.description.slice(0, 280),
        })),
      };
    },
  },
  read_dataset: {
    description:
      'Read one dataset: its description and how many distinct approved rows the seller lets the room measure.',
    parameters: {
      type: 'object',
      additionalProperties: false,
      required: ['id'],
      properties: { id: { type: 'string', maxLength: 256 } },
    },
    run(view, { id }) {
      const item = view.dataset(id);
      const rows = view.rows(item);
      return {
        ...listing(item),
        approvedRows: rows ? (disclosedSize(rows) ?? SUPPRESSED) : 'none',
      };
    },
  },
  count_rows: {
    description:
      'For each term separately, count the distinct approved rows of one dataset that contain it, ignoring case. A count comes back withheld when fewer than five of the rows the buyer cannot read are on either side of it.',
    parameters: {
      type: 'object',
      additionalProperties: false,
      required: ['id', 'terms'],
      properties: {
        id: { type: 'string', maxLength: 256 },
        terms: {
          type: 'array',
          minItems: 1,
          maxItems: 4,
          items: { type: 'string', minLength: 1, maxLength: 60 },
        },
      },
    },
    run(view, { id, terms }) {
      const item = view.dataset(id);
      const rows = view.rows(item);
      if (!rows) return { id, error: 'This dataset has no approved rows.' };
      return { id, counts: countTerms(rows, terms) };
    },
  },
  submit_answer: {
    description:
      'Submit the final answer once the searches and counts are done. Returns an error to fix if a check fails.',
  },
};

export function loadSkill(
  url = new URL('./skills/public-index-search/SKILL.md', import.meta.url),
) {
  const match = /^---\n([\s\S]*?)\n---\n([\s\S]*)$/.exec(
    readFileSync(url, 'utf8'),
  );
  const meta = match ? parse(match[1]) : null;
  if (
    meta?.spec !== 'taskspec/2.0' ||
    meta.harness?.default !== 'tinfoil' ||
    !meta.inspection?.instructions ||
    !meta.inspection.file_only_question ||
    meta.inspection.tools?.join() !==
      'compare_sample,count_rows,submit_answer' ||
    !meta.inspection.output?.properties?.answer?.maxLength ||
    !['auto', 'required'].includes(meta.harness.tool_choice) ||
    meta.tools?.join() !== Object.keys(TOOLS).join()
  )
    throw new Error('skill_invalid');
  return { meta, instructions: match[2].trim() };
}

function openView(catalog) {
  const byId = new Map(catalog.map((item) => [item.id, item]));
  const cache = new Map();
  return {
    entries: catalog.map((item) => ({
      item,
      fields: [item.title, item.supplier, item.description].map((text) =>
        normalize(text ?? '', 600, true),
      ),
    })),
    dataset(id) {
      const item = typeof id === 'string' && byId.get(id);
      requireValid(item);
      return item;
    },
    rows(item) {
      if (!item.rows?.length) return null;
      if (!cache.has(item.id)) cache.set(item.id, approvedRows(item));
      return cache.get(item.id);
    },
  };
}

// Numbers compare by value, so 45% matches an evidence 45.0%. NFKC first, so
// full-width digits cannot slip past the check.
const NUMBER = /\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?/g;
/** @type {(text: string) => Set<string>} */
const numbersIn = (text) =>
  new Set(
    (text.normalize('NFKC').match(NUMBER) ?? []).map((value) =>
      String(Number(value.replaceAll(',', ''))),
    ),
  );

// Project each citation onto this listing before extracting numbers. Opaque
// identifiers, echoed search terms and neighboring hits are not evidence.
function citedValues(output, id) {
  if (!output || output.error) return null;
  const item = output.datasets?.find((hit) => hit.id === id) ?? output;
  if (item.id !== id) return null;
  if (item.counts)
    return item.counts.map((count) => count.matchingRows).join(' ');
  return [item.title, item.supplier, item.description, item.approvedRows].join(
    ' ',
  );
}

// The SKILL's gates: known datasets, cited evidence, cited numbers. Limits come
// from the SKILL's output schema, so the contract has one source. Numbers from
// the buyer's own words, and the count of results, are not claims about data.
function gateProblems(answer, evidence, schema, query) {
  const { summary, results } = schema.properties;
  const item = results.items.properties;
  if (
    typeof answer?.summary !== 'string' ||
    !answer.summary.trim() ||
    answer.summary.length > summary.maxLength
  )
    return [`summary must be 1 to ${summary.maxLength} characters.`];
  if (
    !Array.isArray(answer.results) ||
    answer.results.length > results.maxItems
  )
    return [`results must be a list of at most ${results.maxItems}.`];
  const known = new Map(evidence.map((entry) => [entry.ref, entry]));
  const searches = evidence.filter(
    (e) => e.tool === 'search_catalog' && !e.output.error,
  );
  if (!searches.length)
    return ['Search the catalog before calling submit_answer.'];
  const returned = new Set(
    searches.flatMap((e) => e.output.datasets.map((hit) => hit.id)),
  );
  const asked = numbersIn(query);
  const everything = new Set([...asked, String(answer.results.length)]);
  const problems = [];
  const seen = new Set();
  for (const [index, result] of answer.results.entries()) {
    const at = `results[${index}]`;
    if (
      typeof result?.id !== 'string' ||
      !returned.has(result.id) ||
      seen.has(result.id)
    ) {
      problems.push(
        `${at}.id is not a dataset a tool returned, or repeats one.`,
      );
      continue;
    }
    seen.add(result.id);
    if (
      typeof result.reason !== 'string' ||
      !result.reason.trim() ||
      result.reason.length > item.reason.maxLength
    ) {
      problems.push(
        `${at}.reason must be 1 to ${item.reason.maxLength} characters.`,
      );
      continue;
    }
    const cited = Array.isArray(result.evidence) ? result.evidence : [];
    if (
      !cited.length ||
      cited.length > item.evidence.maxItems ||
      new Set(cited).size !== cited.length
    ) {
      problems.push(
        `${at}.evidence must name 1 to ${item.evidence.maxItems} evidence ids from tool results.`,
      );
      continue;
    }
    const values = cited.map((ref) =>
      citedValues(known.get(ref)?.output, result.id),
    );
    if (values.includes(null)) {
      problems.push(
        `${at}.evidence must cite successful tools for this dataset.`,
      );
      continue;
    }
    const support = new Set([...numbersIn(values.join(' ')), ...asked]);
    for (const number of support) everything.add(number);
    for (const number of numbersIn(result.reason)) {
      if (!support.has(number))
        problems.push(`${at}.reason's ${number} is not in its cited evidence.`);
    }
  }
  for (const number of numbersIn(answer.summary)) {
    if (!everything.has(number))
      problems.push(
        `The summary's ${number} is missing from the cited results.`,
      );
  }
  return problems;
}

// No tool has an execute function, so the SDK returns each call to the loop
// below, which checks it, runs it and numbers its evidence.
const toolset = (definitions) =>
  Object.fromEntries(
    definitions.map(([name, { description, parameters }]) => [
      name,
      tool({ description, inputSchema: jsonSchema(parameters) }),
    ]),
  );

const isObject = (value) =>
  Boolean(value) && typeof value === 'object' && !Array.isArray(value);

export function createIndexAgent({ models, skill = loadSkill() }) {
  const { meta, instructions } = skill;
  const searchTools = toolset(
    meta.tools.map((name) => [
      name,
      name === 'submit_answer'
        ? { ...TOOLS[name], parameters: meta.output }
        : TOOLS[name],
    ]),
  );
  const wanted = {
    effort: meta.harness.reasoning_effort,
    maxOutputTokens: meta.harness.max_output_tokens,
  };
  const budget = {
    ms: meta.budget.wall_clock_s.default * 1000,
    turns: meta.budget.model_turns.default,
    calls: meta.budget.tool_calls.default,
  };

  function run(catalog, query, model, signal) {
    const view = openView(catalog);
    return execute({
      model,
      signal,
      tools: searchTools,
      showPartialEvidence: true,
      system: `${instructions}\n\nWrite the summary and every reason in ${languageOf(query)}.`,
      prompt: query,
      invoke: (name, args) => TOOLS[name].run(view, args),
      submit(args, evidence) {
        const problems = gateProblems(args, evidence, meta.output, query);
        if (problems.length) return { error: problems.slice(0, 6).join(' ') };
        return {
          answer: {
            summary: plainText(args.summary),
            results: args.results.map((result) => ({
              ...listing(view.dataset(result.id)),
              reason: plainText(result.reason),
              evidence: result.evidence,
            })),
          },
        };
      },
    });
  }

  function inspect(item, query, history, sample, model, signal) {
    // Expose only tools scoped to this listing and the current attachment.
    // No model-supplied id, file path or row content is accepted.
    const view = openView([item]);
    const { title, supplier, description, approvedRows } =
      TOOLS.read_dataset.run(view, { id: item.id });
    const facts = {
      title,
      supplier,
      description,
      approvedRows,
      hasSample: Boolean(sample),
    };
    const spec = meta.inspection;
    const question = query || spec.file_only_question;
    const needsCounts = item.rows?.length && requestsTermCounts(query);
    const language = languageOf(query || history.at(-1)?.question || question);
    const termParameters = {
      type: 'object',
      additionalProperties: false,
      required: ['terms'],
      properties: { terms: TOOLS.count_rows.parameters.properties.terms },
    };
    const definitions = {
      compare_sample: {
        description:
          'Measure exact and approximate text overlap between the attached buyer column and approved seller rows. No arguments.',
        parameters: {
          type: 'object',
          properties: {},
          additionalProperties: false,
        },
      },
      count_rows: {
        description: sample
          ? 'Count each keyword in both the attached buyer sample and approved seller rows, with separate denominators.'
          : 'Count each keyword in the distinct approved seller rows. Small counts are withheld.',
        parameters: termParameters,
      },
      submit_answer: {
        description: TOOLS.submit_answer.description,
        parameters: spec.output,
      },
    };
    const tools = toolset(
      spec.tools
        .filter((name) => {
          if (name === 'submit_answer') return true;
          if (name === 'count_rows') return Boolean(item.rows?.length);
          return Boolean(sample);
        })
        .map((name) => [name, definitions[name]]),
    );

    let comparison;
    return execute({
      model,
      signal,
      tools,
      system: [
        spec.instructions,
        needsCounts &&
          'Call count_rows for the requested keyword(s) and report those results, even when also comparing overlap.',
        `Respond in ${language}.`,
      ]
        .filter(Boolean)
        .join('\n'),
      prompt: JSON.stringify({ facts, history, question }),
      invoke(name, args) {
        if (name === 'compare_sample') {
          requireValid(sample && Object.keys(args).length === 0);
          comparison ??= compareDistinct(sample, view.rows(item));
          const withheld = 'Withheld by the room to protect small groups.';
          return {
            buyerRows: comparison.buyerRows,
            exact: comparison.exact ?? withheld,
            approximate: comparison.approximate ?? withheld,
          };
        }
        requireValid(
          Object.keys(args).length === 1 && Object.hasOwn(args, 'terms'),
        );
        requireValid(name === 'count_rows');
        return {
          sellerCounts: countTerms(view.rows(item), args.terms),
          // The model never reads the attachment, so all of it is hidden.
          ...(sample && {
            buyerCounts: countTerms(
              { all: sample, hidden: sample },
              args.terms,
            ),
          }),
        };
      },
      submit({ answer }, evidence) {
        if (sample && !comparison)
          return {
            error:
              'Call compare_sample with {} before answering about the attachment.',
          };
        if (
          needsCounts &&
          !evidence.some(({ output }) => output.sellerCounts?.length)
        )
          return {
            error:
              'The buyer also asked about keyword frequency. Call count_rows before answering.',
          };
        if (
          typeof answer !== 'string' ||
          !answer.trim() ||
          answer.length > spec.output.properties.answer.maxLength
        )
          return { error: 'Supply a concise non-empty answer.' };
        const counts = evidence.flatMap(({ output }) =>
          [...(output.sellerCounts ?? []), ...(output.buyerCounts ?? [])].map(
            ({ matchingRows }) => matchingRows,
          ),
        );
        const allowed = numbersIn(
          [
            query,
            JSON.stringify(facts),
            JSON.stringify(comparison),
            ...counts,
          ].join(' '),
        );
        for (const value of numbersIn(answer)) {
          if (!allowed.has(value))
            return {
              error: `Use only current evidence. Unsupported number: ${value}.`,
            };
        }
        return { answer: plainText(answer), ...(comparison && { comparison }) };
      },
    });
  }

  async function execute({
    model,
    signal,
    tools,
    system,
    prompt,
    invoke,
    submit,
    showPartialEvidence = false,
  }) {
    const started = Date.now();
    const messages = [{ role: 'user', content: prompt }];
    const evidence = [];
    let inference = null;
    let calls = 0;
    let turns = 0;
    const report = (extra) => ({
      ...extra,
      evidence: extra.error && !showPartialEvidence ? [] : evidence,
      model: model.id,
      inference,
      run: { turns, toolCalls: calls, ms: Date.now() - started },
    });

    while (turns < budget.turns) {
      const left = budget.ms - (Date.now() - started);
      if (left <= 0) break;
      turns++;
      const timeout = AbortSignal.timeout(left);
      let reply = null;
      let failed = false;
      try {
        reply = await generateText({
          ...models.callSettings(model, wanted),
          // Closed models refuse a forced call or stall on it, so the loop
          // asks them again when a reply comes without one.
          toolChoice: model.enclave ? meta.harness.tool_choice : 'auto',
          system,
          messages,
          tools,
          abortSignal: AbortSignal.any([signal, timeout]),
        });
      } catch (error) {
        if (timeout.aborted) break;
        // Nothing of the error leaves the room, because it can quote a prompt.
        failed = !ToolChoiceViolationError.isInstance(error);
      }
      // A failed call needs this check too, or the page would go on showing
      // the last proof.
      if (model.enclave && !signal.aborted) {
        inference = await models.verifyInference();
        if (!inference.verified) return report({ error: 'model_unavailable' });
      }
      if (failed || signal.aborted) return report({ error: 'model_unavailable' });
      if (reply?.finishReason === 'content-filter')
        return report({ error: 'model_refused' });
      if (!reply?.toolCalls.length) {
        messages.push(...(reply?.responseMessages ?? []), {
          role: 'user',
          content: 'Finish by calling submit_answer.',
        });
        continue;
      }
      // The reply goes back whole, so the model keeps its own reasoning. The
      // SDK has already answered calls to unknown tools or with broken JSON.
      messages.push(...reply.responseMessages);
      const results = [];
      for (const call of reply.toolCalls.filter((item) => !item.invalid)) {
        const { toolCallId, toolName, input } = call;
        let output;
        if (!isObject(input)) {
          output = { error: 'Arguments must be a JSON object.' };
        } else if (toolName === 'submit_answer') {
          output =
            reply.toolCalls.length > 1
              ? {
                  error:
                    'Read the tool results, then submit the answer in a separate turn.',
                }
              : submit(input, evidence);
          if (!output.error) return report(output);
        } else if (calls >= budget.calls) {
          output = { error: 'The tool budget is spent. Call submit_answer.' };
        } else {
          calls++;
          let result;
          try {
            result = invoke(toolName, input);
          } catch {
            result = { error: 'Invalid arguments or an unknown dataset id.' };
          }
          const ref = `E${evidence.length + 1}`;
          evidence.push({ ref, tool: toolName, input, output: result });
          output = { evidence: ref, ...result };
        }
        results.push({
          type: 'tool-result',
          toolCallId,
          toolName,
          output: { type: 'json', value: output },
        });
      }
      if (results.length) messages.push({ role: 'tool', content: results });
    }
    return report({ error: 'agent_budget' });
  }

  return { models: models.MODELS, verify: models.verifyInference, run, inspect };
}
