import { tool, type ToolSet } from "ai";
import { z } from "zod";
import { ident, withReader } from "./db.ts";
import type { Dataset } from "./dataset.ts";
import { estimateCount } from "./estimate.ts";
import { formatRows, type Cell } from "./format.ts";
import type { Connection } from "./room.ts";
import { searchExamples } from "./search.ts";
import { LIMITS, MAX_RESULT_ROWS, MAX_TOOL_CALLS } from "./settings.ts";

export type Kind = "aggregate" | "search" | "estimate";
export type Refusal = { allowed: false; code: string; message: string };
export type Payload = Record<string, unknown>;

/** Results released during one request. The answer components read their numbers from here, never from model text. */
export class Ledger {
  readonly entries = new Map<number, { kind: Kind; payload: Payload }>();
  private next: number;

  constructor(lastSeq: number) {
    this.next = lastSeq + 1;
  }

  release<T extends Payload>(kind: Kind, payload: T): T & { allowed: true; kind: Kind; seq: number } {
    const seq = this.next++;
    this.entries.set(seq, { kind, payload });
    return { ...payload, allowed: true, kind, seq };
  }
}

const refusal = (code: string, message: string): Refusal => ({ allowed: false, code, message });

// Inside one SELECT, set_config('role', 'none', true) undoes withReader's role and statement timeout, and these functions
// run a query string that could build that call. The raw text is matched, so a name hidden in a literal is refused too,
// and U& escapes are refused because they are the only other way to spell a name.
const UNSAFE_SQL = /set_config|query_to_xml|cursor_to_xml|ts_stat|ts_rewrite|dblink|u&\s*["']/i;

/** Postgres errors that describe the query may be shown; the rest can quote row values. */
function sqlRefusal(error: unknown): Refusal {
  const code = (error as { code?: unknown })?.code;
  if (typeof code !== "string" || !/^[0-9A-Z]{5}$/.test(code)) return refusal("runtime_error", "the query failed while running");
  if (code === "57014") return refusal("timeout", "query exceeded the 15 second limit");
  if (code.startsWith("42")) return refusal("sql_error", String((error as Error).message).split("\n")[0] ?? "invalid query");
  return refusal("runtime_error", `query failed while running (SQLSTATE ${code}); the error text is withheld because it can quote row values`);
}

let estimating = 0;

export function datasetSummary(dataset: Dataset) {
  return {
    id: dataset.id,
    name: dataset.name,
    revision: dataset.revision,
    n_rows: dataset.n_rows,
    pool_rows: dataset.pool_rows,
    columns: dataset.columns,
    derived: dataset.derived,
    roles: dataset.roles,
    policy: dataset.policy,
    card: dataset.card,
    topics: dataset.topics,
  };
}

async function runSql(connection: Connection, ledger: Ledger, sql: string, purpose: string) {
  const { dataset } = connection;
  // Wrapping caps the rows; the newlines keep a trailing line comment from swallowing the wrapper.
  const body = sql.trim().replace(/;\s*$/, "");
  if (UNSAFE_SQL.test(body)) return refusal("sql_refused", "the query calls a function the room does not run; measure with SELECT, joins and aggregates over data");
  const wrapped = `select * from (\n${body}\n) _q limit ${MAX_RESULT_ROWS + 1}`;
  try {
    // The extended protocol takes exactly one statement, so "; reset role" and friends are refused by the server.
    const result = await withReader(connection.sql, dataset.schema_name, (tx) => tx.unsafe(wrapped, { simple: false }).values());
    const types = result.columns.map((column) => column.type);
    return ledger.release("aggregate", {
      columns: result.columns.map((column) => column.name),
      rows: formatRows(result.slice(0, MAX_RESULT_ROWS), types, dataset.policy.sig_digits, dataset.policy.max_string_len),
      truncated: result.length > MAX_RESULT_ROWS,
      suppressed: null,
      sql: body,
      ...(purpose ? { purpose } : {}),
    });
  } catch (error) {
    return sqlRefusal(error);
  }
}

async function search(connection: Connection, ledger: Ledger, input: { description: string; keywords: string; limit: number }) {
  const { dataset, sql } = connection;
  const limit = Math.max(1, Math.min(input.limit, dataset.policy.max_rows_per_query));
  const ranked = await searchExamples(connection, { ...input, limit });
  const names = dataset.columns.map((column) => column.name);

  // Only preview rows are shown; the id list comes from a pool-only search, and the filter repeats the rule.
  const result = await sql
    .unsafe(
      `select ${names.map(ident).join(", ")}, __row_id from ${ident(dataset.schema_name)}.data where __in_pool and __row_id = any($1::int[])`,
      [ranked.map((item) => item.rowId)],
    )
    .values();
  const types = result.columns.map((column) => column.type);
  const byId = new Map(result.map((row) => [Number(row[row.length - 1]), row.slice(0, -1)]));
  const rows = ranked.flatMap(({ rowId, score }) => {
    const cells = byId.get(rowId);
    if (!cells) return [];
    const [formatted = []] = formatRows([cells], types, dataset.policy.sig_digits);
    const record: Record<string, Cell> = Object.fromEntries(names.map((name, i) => [name, formatted[i] ?? null]));
    return [{ ...record, relevance: Number(score.toFixed(4)) }];
  });

  return ledger.release("search", {
    description: input.description,
    keywords: input.keywords,
    rows,
    from_pool_only: true,
    rows_charged: 0,
    rows_withheld_by_budget: 0,
  });
}

async function estimate(connection: Connection, ledger: Ledger, input: { predicate: string; labels?: number }, signal: AbortSignal) {
  if (estimating >= LIMITS.concurrentEstimates) return refusal("busy", "another estimate is running; try again in a minute");
  estimating += 1;
  try {
    const { dataset } = connection;
    const labels = Math.min(Math.max(input.labels ?? dataset.policy.estimate_labels, 120), dataset.policy.estimate_labels * 2);
    const result = await estimateCount(connection, input.predicate, labels, signal);
    return ledger.release("estimate", {
      predicate: input.predicate,
      released: true,
      estimate: result.estimate,
      interval_95: [result.low, result.high],
      note: `counts rows the labeling model judges as matching, out of ${dataset.n_rows}`,
      labels_used: result.labels,
      labels_dropped: result.dropped,
      proxy_examples: result.examples,
      strata: result.strata,
    });
  } finally {
    estimating -= 1;
  }
}

/** The measurement tools of the seller-hosted Ask, without its release gate, capped per question. */
export function measurementTools(connection: Connection, ledger: Ledger, signal: AbortSignal): ToolSet {
  let calls = 0;
  const guarded = <I,>(run: (input: I) => Promise<unknown>) => async (input: I) => {
    calls += 1;
    if (calls > MAX_TOOL_CALLS) return refusal("tool_limit", `the limit of ${MAX_TOOL_CALLS} tool calls for one question is reached; answer with what you have`);
    try {
      return await run(input);
    } catch {
      // A thrown error would reach the model with its message, which can quote rows; a fixed code cannot.
      return refusal("tool_failed", "the measurement failed; try a different one");
    }
  };

  return {
    describe_dataset: tool({
      description: "The dataset card, columns with their meaning, derived columns with the SQL that defines them, topic names, and the policy. Free; call it first.",
      inputSchema: z.object({}),
      execute: guarded(async () => datasetSummary(connection.dataset)),
    }),
    run_sql: tool({
      description:
        "Run one read-only PostgreSQL SELECT over the table `data`. At most 200 rows come back. Use aggregates to measure; never use it to dump rows.",
      inputSchema: z.object({
        sql: z.string().min(1).max(4000).describe("A single SELECT over the table data."),
        purpose: z.string().max(300).describe("One sentence on what this query measures."),
      }),
      execute: guarded((input: { sql: string; purpose: string }) => runSql(connection, ledger, input.sql, input.purpose)),
    }),
    search_examples: tool({
      description:
        "Find verbatim example rows in the preview pool that match a description, ranked by meaning and keywords. Only preview rows can be shown, so absence here does not mean absence in the full dataset; use estimate_count for that.",
      inputSchema: z.object({
        description: z.string().min(2).max(500).describe("What the rows should be about, in any language."),
        keywords: z.string().max(200).describe("English keywords for full-text matching; may be empty."),
        limit: z.number().int().min(1).max(20).default(5),
      }),
      execute: guarded((input: { description: string; keywords: string; limit: number }) => search(connection, ledger, input)),
    }),
    estimate_count: tool({
      description:
        "Estimate how many rows in the full dataset match a plain-language condition, with a 95% interval. A labeling model reads a few hundred stratified samples. Use it for questions such as how many rows ask for legal advice.",
      inputSchema: z.object({
        predicate: z.string().min(4).max(400).describe("The condition a row must meet, stated about the row's content."),
        labels: z.number().int().min(120).max(1200).optional().describe("Rows to label; more narrows the interval and takes longer."),
      }),
      execute: guarded((input: { predicate: string; labels?: number }) => estimate(connection, ledger, input, signal)),
    }),
  };
}
