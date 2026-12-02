import { readFileSync } from "node:fs";
import postgres from "postgres";
import { SUPABASE_CA } from "./settings.ts";

export type Sql = postgres.Sql;
export type Tx = postgres.TransactionSql;

const ca = readFileSync(SUPABASE_CA, "utf8");

/**
 * The seller's database through the Supavisor transaction pooler. Certificates are checked against Supabase's root,
 * so nobody on the network between the enclave and the database can read the rows or the password.
 */
export function connectDatabase(url: string): Sql {
  const target = new URL(url);
  // A query string could carry sslmode=disable; the TLS policy below is the only one that applies.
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

/**
 * Buyer-shaped SQL runs read only as askdata_room_reader, which reads this dataset's data table and nothing else. The
 * platform's askdata_reader would also read every other dataset and the query statistics of the platform's own Ask.
 */
export async function withReader<T>(sql: Sql, schema: string, fn: (tx: Tx) => Promise<T>): Promise<T> {
  const result = await sql.begin("read only", async (tx) => {
    await tx`set local role askdata_room_reader`;
    await tx`set local statement_timeout = '15s'`;
    await tx.unsafe(`set local search_path = ${ident(schema)}, pg_catalog`);
    return fn(tx);
  });
  return result as T;
}

export function ident(name: string): string {
  return `"${name.replaceAll('"', '""')}"`;
}
