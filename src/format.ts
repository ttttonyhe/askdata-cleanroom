export type Cell = string | number | boolean | null;

const INT8 = 20;
const NUMERIC = 1700;

/** Drivers return int8 and numeric as strings or bigints; results carry them as numbers. */
function fromPg(value: unknown, typeOid: number): unknown {
  if (value === null || value === undefined) return null;
  if ((typeOid === INT8 || typeOid === NUMERIC) && (typeof value === "string" || typeof value === "bigint")) {
    const n = Number(value);
    return typeOid === INT8 && !Number.isSafeInteger(n) ? value.toString() : n;
  }
  return value;
}

function roundSig(x: number, digits: number): number {
  if (x === 0 || !Number.isFinite(x)) return x;
  return Number(x.toPrecision(digits));
}

function formatValue(value: unknown, sigDigits: number, maxStringLen: number): Cell {
  if (value === null || value === undefined) return null;
  if (typeof value === "boolean") return value;
  if (typeof value === "number") {
    if (!Number.isFinite(value)) return null;
    return Number.isInteger(value) ? value : roundSig(value, sigDigits);
  }
  if (typeof value === "bigint") return value.toString();
  if (value instanceof Date) return value.toISOString();

  const text = typeof value === "string" ? value : JSON.stringify(value);
  return maxStringLen && text.length > maxStringLen ? `${text.slice(0, maxStringLen)}...` : text;
}

export function formatRows(rows: unknown[][], typeOids: number[], sigDigits: number, maxStringLen = 0): Cell[][] {
  return rows.map((row) => row.map((value, i) => formatValue(fromPg(value, typeOids[i] ?? 0), sigDigits, maxStringLen)));
}
