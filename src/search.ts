import { ident } from "./db.ts";
import { embedQuery, vectorLiteral } from "./embedder.ts";
import type { Connection } from "./room.ts";

const RECALL = 50;
const RRF_K = 60;

export type Ranked = { rowId: number; score: number };

/** Hybrid search over preview rows: dense and full-text lists fused by reciprocal rank. */
export async function searchExamples(connection: Connection, input: { description: string; keywords: string; limit: number }): Promise<Ranked[]> {
  const { dataset, sql } = connection;
  const schema = ident(dataset.schema_name);
  const vector = vectorLiteral(await embedQuery(dataset.embedding, input.description));

  const [dense, lexical] = await Promise.all([
    sql.unsafe<{ __row_id: number }[]>(
      `select __row_id from ${schema}.search where __in_pool
       order by embedding operator(extensions.<=>) $1::extensions.halfvec limit ${RECALL}`,
      [vector],
    ),
    input.keywords.trim()
      ? sql.unsafe<{ __row_id: number }[]>(
          `select __row_id from ${schema}.search
           where __in_pool and fts @@ websearch_to_tsquery('english', $1)
           order by ts_rank_cd(fts, websearch_to_tsquery('english', $1)) desc limit ${RECALL}`,
          [input.keywords],
        )
      : Promise.resolve([]),
  ]);

  const fused = new Map<number, number>();
  for (const list of [dense, lexical]) {
    list.forEach((row, rank) => fused.set(row.__row_id, (fused.get(row.__row_id) ?? 0) + 1 / (RRF_K + rank + 1)));
  }
  return [...fused.entries()]
    .sort((a, b) => b[1] - a[1])
    .slice(0, input.limit)
    .map(([rowId, score]) => ({ rowId, score }));
}
