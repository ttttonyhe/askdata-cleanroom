import { K, releasable } from './gate.mjs';

// Per-request lexical similarity. Sixteen MinHash lanes over Unicode character
// trigrams keep the pairwise comparison independent of row length. No model
// or buyer-derived identifiers are sent anywhere.
const LANES = 16;
const REQUIRED = 12;

function signature(text) {
  const chars = Array.from(text, (c) => c.codePointAt(0));
  if (chars.length < 3) return null;
  const minima = new Uint32Array(LANES).fill(0xffffffff);
  for (let i = 2; i < chars.length; i++) {
    const gram =
      Math.imul(chars[i - 2], 0x9e3779b1) ^
      Math.imul(chars[i - 1], 0x85ebca77) ^
      chars[i];
    for (let lane = 0; lane < LANES; lane++) {
      let h = gram ^ Math.imul(lane + 1, 0x9e3779b9);
      h = Math.imul(h ^ (h >>> 16), 0x85ebca6b);
      h = Math.imul(h ^ (h >>> 13), 0xc2b2ae35);
      const value = (h ^ (h >>> 16)) >>> 0;
      if (value < minima[lane]) minima[lane] = value;
    }
  }
  return minima;
}

function similar(a, b) {
  let equal = 0;
  for (let i = 0; i < LANES; i++) {
    if (a[i] === b[i]) equal++;
    if (equal === REQUIRED) return true;
    if (i + 1 - equal > LANES - REQUIRED) return false;
  }
  return false;
}

// The conversational agent reuses these validated sets across tool calls.
export function compareDistinct(buyer, seller) {
  if (!seller.size)
    return {
      available: false,
      buyerRows: buyer.size,
      exact: null,
      approximate: null,
    };
  // Do not disclose an exact or approximate match supported by just one
  // seller row repeated across many distinct buyer rows.
  const support = new Set();
  const candidates = [];
  for (const row of seller) {
    if (buyer.has(row)) support.add(row);
    const sig = signature(row);
    if (sig) candidates.push({ row, sig });
  }
  const exact = support.size;
  let covered = exact;
  for (const row of buyer) {
    if (seller.has(row)) continue;
    const sig = signature(row);
    if (!sig) continue;
    const match = candidates.find((candidate) => similar(sig, candidate.sig));
    if (match) {
      covered++;
      support.add(match.row);
    }
  }
  const showExact =
    releasable(exact, buyer.size) && releasable(exact, seller.size);
  // Releasing both fractions also releases their difference.
  const showCovered =
    releasable(covered, buyer.size) &&
    releasable(support.size, seller.size) &&
    (!showExact || (covered - exact >= K && support.size - exact >= K));
  const coverage = (count) => ({
    count,
    percent: Number(((count * 100) / buyer.size).toFixed(1)),
  });
  return {
    available: true,
    buyerRows: buyer.size,
    exact: showExact ? coverage(exact) : null,
    approximate: showCovered ? coverage(covered) : null,
  };
}
