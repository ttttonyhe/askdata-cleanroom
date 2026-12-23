import { setImmediate } from "node:timers/promises";

/** Refuses a request. Nobody outside learns which check failed. */
export function check(ok: unknown): asserts ok {
  if (!ok) throw new Error("request_refused");
}

/** Computes for the first caller and shares the result with the rest. A failure is forgotten, so the next caller tries again. */
export function shared<T>(compute: () => Promise<T>): () => Promise<T> {
  let result: Promise<T> | null = null;
  return () =>
    (result ??= compute().catch((error: unknown) => {
      result = null;
      throw error;
    }));
}

/** A limited number of places. `using` one gives it back at the end of the block, and null means that all are taken. */
export function places(limit: number): () => Disposable | null {
  let taken = 0;
  return () => {
    if (taken >= limit) return null;
    taken += 1;
    return { [Symbol.dispose]: () => void (taken -= 1) };
  };
}

const TURN_MS = 10;
let turnEnds = 0;
let line = Promise.resolve();

async function waitBehind(others: Promise<void>): Promise<void> {
  await others;
  await setImmediate();
}

/**
 * Keeps long loops from holding the only thread. Each awaits this in every round, and loops that run at the same time
 * line up, so that other requests go first after every turn of any of them.
 */
export async function turn(): Promise<void> {
  if (performance.now() < turnEnds) return;
  line = waitBehind(line);
  await line;
  turnEnds = performance.now() + TURN_MS;
}

/** The position of the first number that is not below `value`. */
export function lowerBound(sorted: ArrayLike<number>, value: number): number {
  let low = 0;
  let high = sorted.length;
  while (low < high) {
    const middle = (low + high) >>> 1;
    if ((sorted[middle] as number) < value) low = middle + 1;
    else high = middle;
  }
  return low;
}
