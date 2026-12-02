import { z } from "zod";
import type { Sql } from "./db.ts";

const Column = z.object({
  name: z.string(),
  type: z.string(),
  about: z.string(),
  derived: z.boolean(),
  sql: z.string().nullable(),
});

const Probe = z.object({ text: z.string(), vector: z.array(z.number()) });

const EmbeddingSpec = z.object({
  id: z.string(),
  dims: z.number().int().positive(),
  query_prefix: z.string(),
  document_template: z.string(),
  probes: z.array(Probe),
});

const Policy = z.object({
  k_min_rows: z.number().int(),
  max_string_len: z.number().int(),
  sig_digits: z.number().int(),
  estimate_labels: z.number().int(),
  max_rows_per_query: z.number().int(),
});

const Dataset = z.object({
  id: z.string(),
  revision: z.string(),
  schema_name: z.string().regex(/^ds_[0-9a-f]{12}$/),
  name: z.string(),
  n_rows: z.number().int(),
  pool_rows: z.number().int(),
  columns: z.array(Column),
  roles: z.object({
    input: z.string().optional(),
    output: z.string().optional(),
    title: z.string(),
    text: z.string(),
    stratify: z.string().optional(),
  }),
  card: z.record(z.string(), z.unknown()),
  policy: Policy,
  derived: z.array(z.object({ name: z.string(), sql: z.string(), about: z.string() })),
  embedding: EmbeddingSpec,
  topics: z.array(z.object({ name: z.string(), about: z.string() })),
});

export type Dataset = z.infer<typeof Dataset>;
export type EmbeddingSpec = z.infer<typeof EmbeddingSpec>;

/** The newest published revision of one dataset, as the seller's own stack publishes it. */
export async function loadDataset(sql: Sql, id: string): Promise<Dataset> {
  const [row] = await sql`
    select id, revision, schema_name, name, n_rows, pool_rows, columns, roles, card, policy, derived, embedding, topics
    from askdata.datasets
    where id = ${id} and published
    order by created_at desc
    limit 1`;
  if (!row) throw new Error(`no published dataset named ${id}`);
  return Dataset.parse(row);
}

/** SQL for a role template such as "{question}": coalesce(col::text, '') pieces joined with ||. */
export function templateSql(template: string, dataset: Dataset): string {
  const known = new Set(dataset.columns.map((column) => column.name));
  const parts = template
    .split(/(\{[^}]+\})/)
    .filter(Boolean)
    .map((part) => {
      const name = part.startsWith("{") ? part.slice(1, -1) : null;
      if (name === null) return `'${part.replaceAll("'", "''")}'`;
      if (!known.has(name)) throw new Error(`template column ${name} is not in the dataset`);
      return `coalesce("${name.replaceAll('"', '""')}"::text, '')`;
    });
  return parts.length ? parts.join(" || ") : "''";
}
