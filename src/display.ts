import { tool, type ToolSet } from "ai";
import { z } from "zod";
import type { Dataset } from "./dataset.ts";
import { MAX_COMPONENTS, MAX_RESULT_ROWS } from "./settings.ts";
import type { Kind, Ledger, Payload } from "./tools.ts";

// Answer components the agent places between its sentences: the model picks the component and points at a released
// result by seq; the values are read from that result here, so a number on screen is never one the model mistyped.

type Cell = string | number | boolean | null;
type Table = { columns: string[]; rows: Cell[][] };
type Entry = { seq: number; kind: Kind; payload: Payload };

class DisplayError extends Error {}

function released(ledger: Ledger, seq: number, kinds: Kind[]): Entry {
  const entry = ledger.entries.get(seq);
  if (!entry) throw new DisplayError(`there is no result #${seq} in this answer; cite a seq a tool returned in this answer`);
  if (!kinds.includes(entry.kind)) throw new DisplayError(`#${seq} is a ${entry.kind} result; this component needs ${kinds.join(" or ")}`);
  return { seq, ...entry };
}

function table(entry: Entry): Table {
  const { columns, rows } = entry.payload as { columns?: string[]; rows?: Cell[][] };
  if (!Array.isArray(columns) || !Array.isArray(rows)) throw new DisplayError(`#${entry.seq} has no result table`);
  return { columns, rows };
}

/** A chart of a result run_sql cut short would pass for the whole, so the agent has to ask for fewer groups first. */
function whole(entry: Entry): Table {
  if ((entry.payload as { truncated?: boolean }).truncated) {
    throw new DisplayError(`#${entry.seq} stops at ${MAX_RESULT_ROWS} rows; query again with fewer groups, such as wider buckets`);
  }
  return table(entry);
}

function column(data: Table, name: string, seq: number): number {
  const index = data.columns.indexOf(name);
  if (index < 0) throw new DisplayError(`#${seq} has no column ${name}; its columns are ${data.columns.join(", ")}`);
  return index;
}

const number = (value: Cell | undefined, where: string): number => {
  if (typeof value !== "number") throw new DisplayError(`${where} is not a number`);
  return value;
};

const Seq = z.number().int().positive().describe("The seq of the tool result that holds the data.");

const Figures = z.object({
  title: z.string().max(80).describe("A short heading in plain words."),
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
});

const Breakdown = z.object({
  title: z.string().max(80),
  seq: Seq,
  label_column: z.string(),
  value_column: z.string(),
  total: z.number().positive().optional().describe("Total the shares are taken of; defaults to the sum of the bars."),
  limit: z.number().int().min(2).max(30).default(10),
});

const Distribution = z.object({
  title: z.string().max(80),
  seq: Seq,
  bucket_column: z.string().describe("Column with each bucket's lower bound."),
  count_column: z.string(),
  unit: z.string().max(20).describe("Unit of the buckets, such as words."),
  marker: z.object({ label: z.string().max(30), value: z.number() }).optional(),
});

const EstimateCard = z.object({ title: z.string().max(80), seq: Seq });

const Examples = z.object({
  title: z.string().max(80),
  seq: Seq,
  rows: z.array(z.number().int().min(0)).min(1).max(5).optional().describe("0-based positions in that result; defaults to the first three."),
});

const Scorecard = z.object({
  title: z.string().max(80),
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
});

function resolvers(dataset: Dataset, ledger: Ledger) {
  return {
    show_figures: {
      description: "Headline numbers, one to four, each read from a released result: a count, a share, a median. Use it to lead an answer whose point is a number.",
      input: Figures,
      resolve: (input: z.infer<typeof Figures>) => ({
        title: input.title,
        figures: input.figures.map((figure) => {
          const data = table(released(ledger, figure.seq, ["aggregate"]));
          const value = number(data.rows[figure.row]?.[column(data, figure.column, figure.seq)], `#${figure.seq} ${figure.column}`);
          return { label: figure.label, value, unit: figure.unit ?? null, share: figure.share_of ? value / figure.share_of : null, seq: figure.seq };
        }),
      }),
    },
    show_breakdown: {
      description: "Rows split into categories as ranked bars, read from a released GROUP BY result, for example rows per topic or per source.",
      input: Breakdown,
      resolve: (input: z.infer<typeof Breakdown>) => {
        const data = whole(released(ledger, input.seq, ["aggregate"]));
        const labels = column(data, input.label_column, input.seq);
        const values = column(data, input.value_column, input.seq);
        const bars = data.rows.map((row) => ({ label: String(row[labels]), value: number(row[values], `#${input.seq} ${input.value_column}`) }));
        const total = input.total ?? bars.reduce((sum, bar) => sum + bar.value, 0);
        return {
          title: input.title,
          bars: bars.slice(0, input.limit).map((bar) => ({ ...bar, share: total ? bar.value / total : null })),
          more: Math.max(0, bars.length - input.limit),
          total,
          withheld: null,
          seq: input.seq,
        };
      },
    },
    show_distribution: {
      description: "A histogram read from a released result that counts rows per numeric bucket, for example answer length in steps of 10 words. Optionally mark a value such as the median.",
      input: Distribution,
      resolve: (input: z.infer<typeof Distribution>) => {
        const data = whole(released(ledger, input.seq, ["aggregate"]));
        const bucket = column(data, input.bucket_column, input.seq);
        const count = column(data, input.count_column, input.seq);
        const buckets = data.rows
          .map((row) => ({ start: number(row[bucket], `#${input.seq} ${input.bucket_column}`), count: number(row[count], `#${input.seq} ${input.count_column}`) }))
          .sort((a, b) => a.start - b.start);
        return { title: input.title, buckets, unit: input.unit, marker: input.marker ?? null, seq: input.seq };
      },
    },
    show_estimate: {
      description: "An estimated count with its 95% interval, read from a released estimate_count result. Use it whenever an answer rests on an estimate.",
      input: EstimateCard,
      resolve: (input: z.infer<typeof EstimateCard>) => {
        const payload = released(ledger, input.seq, ["estimate"]).payload;
        return {
          title: input.title,
          predicate: payload.predicate,
          released: payload.released,
          estimate: payload.estimate,
          interval: payload.interval_95,
          total: dataset.n_rows,
          labels: payload.labels_used,
          note: payload.note,
          seq: input.seq,
        };
      },
    },
    show_examples: {
      description: "Verbatim example rows from the preview set, read from a released search_examples result. Pick the rows that best illustrate the point.",
      input: Examples,
      resolve: (input: z.infer<typeof Examples>) => {
        const entry = released(ledger, input.seq, ["search"]);
        const records = (entry.payload.rows as Record<string, Cell>[] | undefined) ?? [];
        const { input: inputColumn, output: outputColumn } = dataset.roles;
        const picked = (input.rows ?? [0, 1, 2]).map((position) => records[position]).filter((record) => record !== undefined);
        if (!picked.length) throw new DisplayError(`#${input.seq} has no rows at those positions`);
        return {
          title: input.title,
          examples: picked.map((record) => ({
            prompt: inputColumn ? String(record[inputColumn] ?? "") : null,
            response: outputColumn ? String(record[outputColumn] ?? "") : null,
            fields: inputColumn && outputColumn ? null : record,
          })),
          seq: input.seq,
        };
      },
    },
    show_scorecard: {
      description:
        "A fit assessment for questions such as whether the data suits a use: two to eight criteria, each with a verdict and the released results it rests on. Verdicts must follow from the cited results.",
      input: Scorecard,
      resolve: (input: z.infer<typeof Scorecard>) => {
        for (const seq of new Set(input.items.flatMap((item) => item.seqs))) released(ledger, seq, ["aggregate", "search", "estimate"]);
        return input;
      },
    },
  };
}

export const COMPONENTS = ["show_figures", "show_breakdown", "show_distribution", "show_estimate", "show_examples", "show_scorecard"];

export const isComponent = (toolName: string) => COMPONENTS.includes(toolName);

/** AI SDK tools for the answer components; a bad reference comes back as { error } so the model can fix it. */
export function displayTools(dataset: Dataset, ledger: Ledger): ToolSet {
  let shown = 0;
  return Object.fromEntries(
    Object.entries(resolvers(dataset, ledger)).map(([name, component]) => [
      name,
      tool({
        description: component.description,
        inputSchema: component.input as z.ZodType<unknown>,
        execute: async (input: unknown) => {
          if (++shown > MAX_COMPONENTS) return { error: `at most ${MAX_COMPONENTS} components per answer` };
          try {
            return (component.resolve as (value: unknown) => unknown)(input);
          } catch (error) {
            return { error: error instanceof DisplayError ? error.message : "the component could not be built" };
          }
        },
      }),
    ]),
  );
}
