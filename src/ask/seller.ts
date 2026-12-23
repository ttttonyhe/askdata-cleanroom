// The seller's side of Ask (TEE): their database, the dataset it publishes, and the one connection to both.
import { readFileSync } from "node:fs";
import postgres from "postgres";
import { z } from "zod";
import { checkProbes, loadEmbedder } from "./embedder.ts";

const DATASET_ID = "voiceassistant-100k";

const Dataset = z.object({
  id: z.string(),
  revision: z.string(),
  schema_name: z.string().regex(/^ds_[0-9a-f]{12}$/),
  name: z.string(),
  n_rows: z.number().int(),
  pool_rows: z.number().int(),
  columns: z.array(z.object({ name: z.string(), type: z.string(), about: z.string(), derived: z.boolean(), sql: z.string().nullable() })),
  roles: z.object({
    input: z.string().optional(),
    output: z.string().optional(),
    title: z.string(),
    text: z.string(),
    stratify: z.string().optional(),
  }),
  card: z.record(z.string(), z.unknown()),
  policy: z.object({
    k_min_rows: z.number().int(),
    max_string_len: z.number().int(),
    sig_digits: z.number().int(),
    estimate_labels: z.number().int(),
    max_rows_per_query: z.number().int(),
  }),
  derived: z.array(z.object({ name: z.string(), sql: z.string(), about: z.string() })),
  embedding: z.object({
    id: z.string(),
    dims: z.number().int().positive(),
    query_prefix: z.string(),
    document_template: z.string(),
    probes: z.array(z.object({ text: z.string(), vector: z.array(z.number()) })),
  }),
  topics: z.array(z.object({ name: z.string(), about: z.string() })),
});

export type Dataset = z.infer<typeof Dataset>;
type Sql = postgres.Sql;
export type Seller = { sql: Sql; dataset: Dataset; probes: number[]; connectedAt: string };

const ca = readFileSync(new URL("../../certs/supabase-root-2021.crt", import.meta.url), "utf8");

/**
 * The database through the Supavisor transaction pooler. Certificates are checked against Supabase's root, so nobody on
 * the network between the enclave and the database can read the rows or the password.
 */
function openDatabase(url: string): Sql {
  const target = new URL(url);
  // A query string could carry sslmode=disable. The TLS policy below is the only one that applies.
  target.search = "";
  return postgres(target.toString(), {
    // Transaction mode cannot keep prepared statements, and pipelining through it left backends stuck in ClientRead.
    prepare: false,
    max_pipeline: 1,
    max: 6,
    idle_timeout: 20,
    connect_timeout: 15,
    ssl: { ca, rejectUnauthorized: true, servername: target.hostname },
    onnotice: () => {},
  });
}

/** The newest published revision of the dataset, as the seller's own stack publishes it. */
async function loadDataset(sql: Sql): Promise<Dataset> {
  const [row] = await sql`
    select id, revision, schema_name, name, n_rows, pool_rows, columns, roles, card, policy, derived, embedding, topics
    from askdata.datasets
    where id = ${DATASET_ID} and published
    order by created_at desc
    limit 1`;
  return Dataset.parse(row);
}

let state: "waiting" | "connecting" | "ready" | "failed" = "waiting";
let failure: string | null = null;
let connection: Seller | null = null;

export const connectedSeller = (): Seller | null => connection;

export function sellerStatus() {
  const dataset = connection?.dataset;
  return {
    state,
    code: failure,
    dataset: dataset ? { id: dataset.id, name: dataset.name, revision: dataset.revision, n_rows: dataset.n_rows } : null,
    probes: connection?.probes ?? null,
    connected_at: connection?.connectedAt ?? null,
  };
}

/** Connects to a database for good. Its credential lives only in this connection, and nothing writes it anywhere. */
export async function connectSeller(databaseUrl: string): Promise<{ state: typeof state; code: typeof failure }> {
  state = "connecting";
  failure = null;
  let sql: Sql | undefined;
  try {
    await loadEmbedder();
    sql = openDatabase(databaseUrl);
    const dataset = await loadDataset(sql);
    const probes = await checkProbes(dataset.embedding);
    if (!probes.length || probes.some((cosine) => cosine < 0.999)) throw Object.assign(new Error(), { code: "embedding_mismatch" });
    connection = { sql, dataset, probes, connectedAt: new Date().toISOString() };
    state = "ready";
  } catch (error) {
    await sql?.end({ timeout: 5 }).catch(() => undefined);
    failure = failureCode(error);
    state = "failed";
  }
  return { state, code: failure };
}

/** Failures leave as fixed codes, because the messages of Postgres and of the network can name hosts and users. */
function failureCode(error: unknown): string {
  const code = String((error as { code?: unknown }).code ?? "");
  if (code === "embedding_mismatch") return code;
  if (code === "28P01" || code === "28000") return "database_auth";
  if (/^ERR_TLS|CERT|VERIFY/.test(code)) return "database_tls";
  if (["ENOTFOUND", "ECONNREFUSED", "ETIMEDOUT", "CONNECT_TIMEOUT", "EAI_AGAIN"].includes(code)) return "database_unreachable";
  return "connect_failed";
}

export const ident = (name: string): string => `"${name.replaceAll('"', '""')}"`;

/** A table of the dataset's own schema. */
export const tableOf = ({ schema_name }: Dataset, table: "data" | "search"): string => `${ident(schema_name)}.${table}`;

/** SQL for a role template such as "{question}": its columns and the text around them, joined with ||. */
export function templateSql(template: string, { columns }: Dataset): string {
  const pieces = template.split(/\{([^}]+)\}/).map((piece, i) => {
    if (i % 2 === 0) return `'${piece.replaceAll("'", "''")}'`;
    if (!columns.some(({ name }) => name === piece)) throw new Error(`template column ${piece} is not in the dataset`);
    return `coalesce(${ident(piece)}::text, '')`;
  });
  return pieces.filter((piece) => piece !== "''").join(" || ") || "''";
}

type Rows = { columns: { name: string; type: number }[]; rows: unknown[][] };

/**
 * Runs a query somebody else wrote. The role reads this dataset's `data` table and nothing else, and the extended
 * protocol takes exactly one statement, so "; reset role" and its like are refused by the server.
 */
export async function runAsReader({ sql, dataset }: Seller, query: string): Promise<Rows> {
  const result = await sql.begin("read only", async (tx) => {
    await tx.unsafe(`
      set local role askdata_room_reader;
      set local statement_timeout = '15s';
      set local search_path = ${ident(dataset.schema_name)}, pg_catalog`);
    return tx.unsafe(query, { simple: false }).values();
  });
  return { columns: result.columns.map(({ name, type }) => ({ name, type })), rows: [...result] };
}
