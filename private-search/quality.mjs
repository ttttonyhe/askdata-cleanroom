import { randomInt } from 'node:crypto';

import {
  approvedRows,
  disclosedSize,
  discloses,
  normalizedRows,
  requireValid,
} from './gate.mjs';
import { duplicateGroups } from './minhash.mjs';
import { MAX_DRAW, MODEL_BATCH } from './quality-labels.mjs';
import { reviewSample } from './quality-model.mjs';

// Partial Fisher-Yates over positions, so repeated values keep their sampling
// weight. Keep original case, indentation and Unicode for both reviewers.
function draw(rows, size) {
  const pool = rows.slice();
  const sample = [];
  while (sample.length < size && pool.length) {
    const i = randomInt(pool.length);
    sample.push(pool[i]);
    pool[i] = pool.at(-1);
    pool.pop();
  }
  return sample;
}

// Where the classifier's own label turns to high quality.
const HIGH = 0.5;

// A new signed snapshot always has a new rows array. Only retain the released
// counts, and never cache a buyer's input or an individual draw.
const sellerCounts = new WeakMap();

// The distinct values behind each figure. Many copies of one value still
// provide just one witness, and the first copy speaks for them all.
function measure(rows, normalized, classify, readable) {
  const texts = new Map();
  for (const [i, value] of normalized.entries())
    if (!texts.has(value)) texts.set(value, rows[i]);
  const high = new Set();
  for (const [value, text] of texts)
    if (classify(text) >= HIGH) high.add(value);
  return { ...duplicateGroups(normalized, readable), high };
}

function buyerFigures(rows, classify) {
  const normalized = normalizedRows(rows, true);
  const { distinct, near, high } = measure(rows, normalized, classify);
  return {
    distinct: distinct.size,
    exact: rows.length - distinct.size,
    near: near.size,
    high: high.size,
  };
}

function sellerFigures(item, classify) {
  const { rows, previews = [] } = item;
  if (sellerCounts.has(rows)) return sellerCounts.get(rows);
  // In this order, no hidden row changes what a preview counts as. A buyer who
  // subtracts the previews would notice.
  requireValid(previews.every((row, i) => row === rows[i]));
  const normalized = normalizedRows(rows, false);
  const { distinct, repeated, near, high } = measure(
    rows,
    normalized,
    classify,
    previews.length,
  );
  const approved = approvedRows(item);
  // A hidden row can repeat a preview, and no buyer can see that it does.
  const unread = {
    ...approved,
    hidden: new Set(normalized.slice(previews.length)),
  };
  const result = {
    distinct: disclosedSize(approved),
    exact: discloses(unread, repeated) ? rows.length - distinct.size : null,
    near: discloses(approved, near) ? near.size : null,
    high: discloses(approved, high) ? high.size : null,
  };
  sellerCounts.set(rows, result);
  return result;
}

export function assess(item, { source, rows, size }, classify) {
  requireValid(Number.isSafeInteger(size) && size >= 1 && size <= MAX_DRAW);
  const buyer = source === 'buyer';
  const { high, ...duplicates } = buyer
    ? buyerFigures(rows, classify)
    : sellerFigures(item, classify);
  const pool = buyer ? rows : (item.previews ?? []);
  const sample = draw(pool, size);
  return {
    sample,
    population: pool.length,
    duplicates,
    classifier: { high, scores: sample.map(classify) },
  };
}

export function review(item, { source, rows }, models, signal) {
  requireValid(
    Array.isArray(rows) && rows.length >= 1 && rows.length <= MODEL_BATCH,
  );
  normalizedRows(rows, true);
  if (source === 'seller') {
    // Check exact strings against this session's current signed pool. Never
    // resolve a buyer-provided offset into the aggregate-only snapshot.
    const remaining = item.previews?.slice() ?? [];
    for (const row of rows) {
      const index = remaining.indexOf(row);
      if (index < 0) return { error: 'no_preview' };
      remaining.splice(index, 1);
    }
  }
  return reviewSample(rows, models, signal);
}
