import { connectDatabase, type Sql } from "./db.ts";
import { loadDataset, type Dataset } from "./dataset.ts";
import { checkProbes, loadEmbedder } from "./embedder.ts";
import { DATASET_ID } from "./settings.ts";

export type RoomState = "waiting" | "connecting" | "ready" | "failed";

export type Connection = { sql: Sql; dataset: Dataset; probes: number[]; connectedAt: string };

let state: RoomState = "waiting";
let failure: string | null = null;
let connection: Connection | null = null;

export class RoomError extends Error {
  readonly code: string;

  constructor(code: string) {
    super(code);
    this.code = code;
  }
}

export const roomState = () => ({ state, code: failure });

export const connected = (): Connection | null => (state === "ready" ? connection : null);

export const busy = () => state === "connecting" || state === "ready";

/** Postgres and network failures become fixed codes; their messages can name hosts or users. */
function failureCode(error: unknown): string {
  if (error instanceof RoomError) return error.code;
  const code = String((error as { code?: unknown })?.code ?? "");
  if (code === "28P01" || code === "28000") return "database_auth";
  if (code.startsWith("ERR_TLS") || code.includes("CERT") || code === "DEPTH_ZERO_SELF_SIGNED_CERT") return "database_tls";
  if (["ENOTFOUND", "ECONNREFUSED", "ETIMEDOUT", "CONNECT_TIMEOUT", "EAI_AGAIN"].includes(code)) return "database_unreachable";
  return "connect_failed";
}

/** The seller's credential lives only in this connection; nothing writes it anywhere. */
export async function connect(databaseUrl: string): Promise<RoomState> {
  state = "connecting";
  failure = null;
  let sql: Sql | undefined;
  try {
    await loadEmbedder();
    sql = connectDatabase(databaseUrl);
    const dataset = await loadDataset(sql, DATASET_ID);
    const probes = await checkProbes(dataset.embedding);
    if (!probes.length || probes.some((cosine) => cosine < 0.999)) throw new RoomError("embedding_mismatch");
    connection = { sql, dataset, probes, connectedAt: new Date().toISOString() };
    state = "ready";
  } catch (error) {
    await sql?.end({ timeout: 5 }).catch(() => undefined);
    failure = failureCode(error);
    state = "failed";
  }
  return state;
}
