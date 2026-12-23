// What the agent of Ask (TEE) can call: tools that measure the seller's data and release results, and components that
// show released results between its sentences.
import { tool, type ToolSet } from "ai";
import { z } from "zod";
import { places } from "../helpers.ts";
import { embedQuery, vectorLiteral } from "./embedder.ts";
import { estimateCount } from "./estimate.ts";
import { ident, runAsReader, tableOf, type Dataset, type Seller } from "./seller.ts";

export const MAX_CALLS = 8;
export const MAX_COMPONENTS = 6;
export const MAX_ROWS = 200;

type Kind = "aggregate" | "search" | "estimate";
type Payload = Record<string, unknown>;

/** The results released in one answer. The model and the page cite them by number, so it counts on from the last answer's. */
class Ledger {
  readonly #released = new Map<number, { kind: Kind; payload: Payload }>();
  #seq: number;

  constructor(lastSeq: number) {
    this.#seq = lastSeq;
  }

  release(kind: Kind, payload: Payload) {
    this.#seq += 1;
    this.#released.set(this.#seq, { kind, payload });
    return { ...payload, allowed: true, kind, seq: this.#seq };
  }

  find(seq: number, ...kinds: Kind[]): Payload {
    const entry = this.#released.get(seq);
    if (!entry) throw new BadReference(`there is no result #${seq} in this answer; cite a seq a tool returned in this answer`);
    if (!kinds.includes(entry.kind)) throw new BadReference(`#${seq} is a ${entry.kind} result; this component needs ${kinds.join(" or ")}`);
    return entry.payload;
  }
}

/** A mistake the model can fix, so its message goes back to the model. */
class BadReference extends Error {}

export function answerTools(seller: Seller, lastSeq: number, signal: AbortSignal): ToolSet {
  const ledger = new Ledger(lastSeq);
  return { ...measuringTools(seller, ledger, signal), ...components(seller.dataset, ledger) };
}

const refusal = (code: string, message: string) => ({ allowed: false, code, message });

const estimates = places(2);

function measuringTools(seller: Seller, ledger: Ledger, signal: AbortSignal): ToolSet {
  const { dataset } = seller;
  const { policy } = dataset;
  let calls = 0;

  const measure = <T>(description: string, inputSchema: z.ZodType<T>, run: (input: T) => Promise<unknown>) =>
    tool({
      description,
      inputSchema,
      execute: async (input: T) => {
        calls += 1;
        if (calls > MAX_CALLS) return refusal("tool_limit", `the limit of ${MAX_CALLS} tool calls for one question is reached; answer with what you have`);
        // The model would read a thrown error, and its message can quote rows.
        return run(input).catch(() => refusal("tool_failed", "the measurement failed; try a different one"));
      },
    });

  return {
    describe_dataset: measure(
      "The dataset card, columns with their meaning, derived columns with the SQL that defines them, topic names, and the policy. Free; call it first.",
      z.object({}),
      async () => {
        const { id, name, revision, n_rows, pool_rows, columns, derived, roles, card, topics } = dataset;
        return { id, name, revision, n_rows, pool_rows, columns, derived, roles, policy, card, topics };
      },
    ),

    run_sql: measure(
      `Run one read-only PostgreSQL SELECT over the table \`data\`. At most ${MAX_ROWS} rows come back. Use aggregates to measure; never use it to dump rows.`,
      z.object({
        sql: z.string().min(1).max(4000).describe("A single SELECT over the table data."),
        purpose: z.string().max(300).describe("One sentence on what this query measures."),
      }),
      async ({ sql, purpose }) => {
        const query = sql.trim().replace(/;\s*$/, "");
        if (UNSAFE_SQL.test(query)) return refusal("sql_refused", "the query calls a function the room does not run; measure with SELECT, joins and aggregates over data");
        try {
          // The newlines keep a trailing line comment from swallowing the limit.
          const { columns, rows } = await runAsReader(seller, `select * from (\n${query}\n) _q limit ${MAX_ROWS + 1}`);
          return ledger.release("aggregate", {
            columns: columns.map(({ name }) => name),
            rows: rows.slice(0, MAX_ROWS).map((row) => row.map((value, i) => cell(value, columns[i]?.type, policy.sig_digits, policy.max_string_len))),
            truncated: rows.length > MAX_ROWS,
            suppressed: null,
            sql: query,
            ...(purpose && { purpose }),
          });
        } catch (error) {
          return sqlRefusal(error);
        }
      },
    ),

    search_examples: measure(
      "Find verbatim example rows in the preview set that match a description, ranked by meaning and keywords. Only preview rows can be shown, so absence here does not mean absence in the full dataset; use estimate_count for that.",
      z.object({
        description: z.string().min(2).max(500).describe("What the rows should be about, in any language."),
        keywords: z.string().max(200).describe("English keywords for full-text matching; may be empty."),
        limit: z.number().int().min(1).max(20).default(5),
      }),
      async ({ description, keywords, limit }) =>
        ledger.release("search", {
          description,
          keywords,
          rows: await searchPreviews(seller, description, keywords, Math.min(limit, policy.max_rows_per_query)),
          from_pool_only: true,
          rows_charged: 0,
          rows_withheld_by_budget: 0,
        }),
    ),

    estimate_count: measure(
      "Estimate how many rows in the full dataset match a plain-language condition, with a 95% interval. A labeling model reads a few hundred stratified samples. Use it for questions such as how many rows ask for legal advice.",
      z.object({
        predicate: z.string().min(4).max(400).describe("The condition a row must meet, stated about the row's content."),
        labels: z.number().int().min(120).max(1200).optional().describe("Rows to label; more narrows the interval and takes longer."),
      }),
      async ({ predicate, labels = policy.estimate_labels }) => {
        using place = estimates();
        if (!place) return refusal("busy", "another estimate is running; try again in a minute");
        const budget = Math.min(Math.max(labels, 120), policy.estimate_labels * 2);
        const result = await estimateCount(seller, predicate, budget, signal);
        return ledger.release("estimate", {
          predicate,
          released: true,
          estimate: result.estimate,
          interval_95: [result.low, result.high],
          note: `counts rows the labeling model judges as matching, out of ${dataset.n_rows}`,
          labels_used: result.labels,
          labels_dropped: result.dropped,
          proxy_examples: result.examples,
          strata: result.strata,
        });
      },
    ),
  };
}

// Inside one SELECT, set_config('role', 'none', true) would undo the reader's role and its time limit, and these
// functions run a query string that could hold such a call. The raw text is matched, so a name inside a literal is
// refused too, and so are U& escapes, the only other way to spell one.
const UNSAFE_SQL = /set_config|query_to_xml|cursor_to_xml|ts_stat|ts_rewrite|dblink|u&\s*["']/i;

/** Postgres errors about the query itself may be shown. The others can quote row values. */
function sqlRefusal(error: unknown) {
  const { code, message } = error as { code?: unknown; message: string };
  if (typeof code !== "string" || !/^[0-9A-Z]{5}$/.test(code)) return refusal("runtime_error", "the query failed while running");
  if (code === "57014") return refusal("timeout", "query exceeded the 15 second limit");
  if (code.startsWith("42")) return refusal("sql_error", message.split("\n")[0] ?? "invalid query");
  return refusal("runtime_error", `query failed while running (SQLSTATE ${code}); the error text is withheld because it can quote row values`);
}

type Cell = string | number | boolean | null;
const INT8 = 20;
const NUMERIC = 1700;

/** A value from Postgres as the model and the page read it, with numbers rounded and long text cut. */
function cell(value: unknown, type: number | undefined, digits: number, longest = 0): Cell {
  if (value === null || value === undefined) return null;
  if (typeof value === "boolean") return value;
  // The driver sends these two as text, because they can exceed a double.
  const number = type === INT8 || type === NUMERIC ? Number(value) : value;
  if (typeof number === "number") {
    if (type === INT8 && !Number.isSafeInteger(number)) return String(value);
    if (!Number.isFinite(number)) return null;
    return Number.isInteger(number) ? number : Number(number.toPrecision(digits));
  }
  if (value instanceof Date) return value.toISOString();
  const text = typeof value === "string" ? value : JSON.stringify(value);
  return longest && text.length > longest ? `${text.slice(0, longest)}...` : text;
}

const RECALL = 50;
const RRF_K = 60;

/** Preview rows for a description: one ranking by meaning and one by keywords, fused by reciprocal rank. */
async function searchPreviews({ sql, dataset }: Seller, description: string, keywords: string, limit: number): Promise<Record<string, Cell>[]> {
  const table = tableOf(dataset, "search");
  const vector = vectorLiteral(await embedQuery(dataset.embedding, description));
  const rankings = await Promise.all([
    sql.unsafe<{ id: number }[]>(
      `select __row_id as id from ${table} where __in_pool
       order by embedding operator(extensions.<=>) $1::extensions.halfvec limit ${RECALL}`,
      [vector],
    ),
    keywords.trim()
      ? sql.unsafe<{ id: number }[]>(
          `select __row_id as id from ${table}
           where __in_pool and fts @@ websearch_to_tsquery('english', $1)
           order by ts_rank_cd(fts, websearch_to_tsquery('english', $1)) desc limit ${RECALL}`,
          [keywords],
        )
      : [],
  ]);
  const scores = new Map<number, number>();
  for (const ranking of rankings) for (const [rank, { id }] of ranking.entries()) scores.set(id, (scores.get(id) ?? 0) + 1 / (RRF_K + rank + 1));
  const best = [...scores].sort((a, b) => b[1] - a[1]).slice(0, limit);

  // Only previews may be shown. The rankings hold nothing else, and this query says so again.
  const names = dataset.columns.map(({ name }) => name);
  const result = await sql
    .unsafe(`select __row_id, ${names.map(ident).join(", ")} from ${tableOf(dataset, "data")} where __in_pool and __row_id = any($1::int[])`, [best.map(([id]) => id)])
    .values();
  const rows = new Map(result.map(([id, ...values]) => [Number(id), values]));
  return best.flatMap(([id, score]) => {
    const values = rows.get(id);
    if (!values) return [];
    const cells = names.map((name, i) => [name, cell(values[i], result.columns[i + 1]?.type, dataset.policy.sig_digits)]);
    return [{ ...Object.fromEntries(cells), relevance: Number(score.toFixed(4)) }];
  });
}

type Table = { columns: string[]; rows: Cell[][]; truncated: boolean };

const Title = z.string().max(80);
const Seq = z.number().int().positive().describe("The seq of the tool result that holds the data.");

export const isComponent = (toolName: string): boolean => toolName.startsWith("show_");

/** The model picks a component and points at a released result. The values come from that result, so the model cannot mistype one. */
function components(dataset: Dataset, ledger: Ledger): ToolSet {
  let shown = 0;
  const component = <T>(description: string, inputSchema: z.ZodType<T>, build: (input: T) => unknown) =>
    tool({
      description,
      inputSchema,
      execute: async (input: T) => {
        shown += 1;
        if (shown > MAX_COMPONENTS) return { error: `at most ${MAX_COMPONENTS} components per answer` };
        try {
          return build(input);
        } catch (error) {
          return { error: error instanceof BadReference ? error.message : "the component could not be built" };
        }
      },
    });

  /** One column of a released table, from top to bottom. A chart of a table that was cut short would pass for all of it. */
  const column = (seq: number, name: string, purpose: "value" | "chart"): Cell[] => {
    const { columns, rows, truncated } = ledger.find(seq, "aggregate") as Table;
    if (purpose === "chart" && truncated) throw new BadReference(`#${seq} stops at ${MAX_ROWS} rows; query again with fewer groups, such as wider buckets`);
    const at = columns.indexOf(name);
    if (at < 0) throw new BadReference(`#${seq} has no column ${name}; its columns are ${columns.join(", ")}`);
    return rows.map((row) => row[at] ?? null);
  };
  const number = (value: Cell | undefined, seq: number, name: string): number => {
    if (typeof value !== "number") throw new BadReference(`#${seq} ${name} is not a number`);
    return value;
  };

  return {
    show_figures: component(
      "Headline numbers, one to four, each read from a released result: a count, a share, a median. Use it to lead an answer whose point is a number.",
      z.object({
        title: Title.describe("A short heading in plain words."),
        figures: z
          .array(
            z.object({
              label: z.string().max(60).describe("What the number is, in plain words."),
              seq: Seq,
              column: z.string().describe("Result column holding the value."),
              row: z.number().int().min(0).default(0).describe("Result row, 0 for the first."),
              share_of: z.number().positive().optional().describe("Also show the value as a percentage of this total."),
              unit: z.string().max(20).optional().describe("Unit after the number, such as words."),
            }),
          )
          .min(1)
          .max(4),
      }),
      ({ title, figures }) => ({
        title,
        figures: figures.map(({ label, seq, column: name, row, share_of, unit = null }) => {
          const value = number(column(seq, name, "value")[row], seq, name);
          return { label, value, unit, share: share_of ? value / share_of : null, seq };
        }),
      }),
    ),

    show_breakdown: component(
      "Rows split into categories as ranked bars, read from a released GROUP BY result, for example rows per topic or per source.",
      z.object({
        title: Title,
        seq: Seq,
        label_column: z.string(),
        value_column: z.string(),
        total: z.number().positive().optional().describe("Total the shares are taken of; defaults to the sum of the bars."),
        limit: z.number().int().min(2).max(30).default(10),
      }),
      ({ title, seq, label_column, value_column, limit, ...input }) => {
        const values = column(seq, value_column, "chart");
        const bars = column(seq, label_column, "chart").map((label, i) => ({ label: String(label), value: number(values[i], seq, value_column) }));
        const total = input.total ?? bars.reduce((sum, bar) => sum + bar.value, 0);
        return {
          title,
          bars: bars.slice(0, limit).map((bar) => ({ ...bar, share: total ? bar.value / total : null })),
          more: Math.max(0, bars.length - limit),
          total,
          withheld: null,
          seq,
        };
      },
    ),

    show_distribution: component(
      "A histogram read from a released result that counts rows per numeric bucket, for example answer length in steps of 10 words. Optionally mark a value such as the median.",
      z.object({
        title: Title,
        seq: Seq,
        bucket_column: z.string().describe("Column with each bucket's lower bound."),
        count_column: z.string(),
        unit: z.string().max(20).describe("Unit of the buckets, such as words."),
        marker: z.object({ label: z.string().max(30), value: z.number() }).optional(),
      }),
      ({ title, seq, bucket_column, count_column, unit, marker = null }) => {
        const counts = column(seq, count_column, "chart");
        const buckets = column(seq, bucket_column, "chart")
          .map((start, i) => ({ start: number(start, seq, bucket_column), count: number(counts[i], seq, count_column) }))
          .sort((a, b) => a.start - b.start);
        return { title, buckets, unit, marker, seq };
      },
    ),

    show_estimate: component(
      "An estimated count with its 95% interval, read from a released estimate_count result. Use it whenever an answer rests on an estimate.",
      z.object({ title: Title, seq: Seq }),
      ({ title, seq }) => {
        const { predicate, released, estimate, interval_95: interval, labels_used: labels, note } = ledger.find(seq, "estimate");
        return { title, predicate, released, estimate, interval, total: dataset.n_rows, labels, note, seq };
      },
    ),

    show_examples: component(
      "Verbatim example rows from the preview set, read from a released search_examples result. Pick the rows that best illustrate the point.",
      z.object({
        title: Title,
        seq: Seq,
        rows: z.array(z.number().int().min(0)).min(1).max(5).default([0, 1, 2]).describe("0-based positions in that result; defaults to the first three."),
      }),
      ({ title, seq, rows }) => {
        const found = ledger.find(seq, "search").rows as Record<string, Cell>[];
        const picked = rows.map((position) => found[position]).filter((row) => row !== undefined);
        if (!picked.length) throw new BadReference(`#${seq} has no rows at those positions`);
        const { input, output } = dataset.roles;
        const examples = picked.map((row) => ({
          prompt: input ? String(row[input] ?? "") : null,
          response: output ? String(row[output] ?? "") : null,
          fields: input && output ? null : row,
        }));
        return { title, examples, seq };
      },
    ),

    show_scorecard: component(
      "A fit assessment for questions such as whether the data suits a use: two to eight criteria, each with a verdict and the released results it rests on. Verdicts must follow from the cited results.",
      z.object({
        title: Title,
        items: z
          .array(
            z.object({
              criterion: z.string().max(60),
              verdict: z.enum(["yes", "partly", "no", "unknown"]),
              detail: z.string().max(200).describe("One plain sentence with the number behind the verdict."),
              seqs: z.array(Seq).max(4),
            }),
          )
          .min(2)
          .max(8),
      }),
      (scorecard) => {
        for (const seq of scorecard.items.flatMap(({ seqs }) => seqs)) ledger.find(seq, "aggregate", "search", "estimate");
        return scorecard;
      },
    ),
  };
}
