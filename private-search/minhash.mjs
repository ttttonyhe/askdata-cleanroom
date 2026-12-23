// All indexes live for one request. Callers normalize first and apply the
// release gate to the counts. No row, sketch or candidate ID leaves this module.
export const MINHASH_COMPONENTS = 128;
export const JACCARD_THRESHOLD = 0.75;
const BAND_WIDTH = 4;
const BANDS = MINHASH_COMPONENTS / BAND_WIDTH;

// A 512-bit parity filter speeds up large buckets of rows sharing a template.
const PARITY_WORDS = 32;
const popcount = new Uint8Array(65536);
for (let i = 1; i < popcount.length; i++)
  popcount[i] = popcount[i >>> 1] + (i & 1);

function sketch(row, dictionary, insert = true) {
  const chars = Array.from(row);
  const grams = new Set();
  for (let i = 2; i < chars.length; i++)
    grams.add(chars[i - 2] + chars[i - 1] + chars[i]);
  // Short strings can only match exactly. Never index an empty signature.
  if (!grams.size) return { row, keys: [] };

  // Give every distinct trigram a collision-free integer ID. Keep these
  // separate from the hashes used to generate LSH candidates.
  const ids = new Uint32Array(grams.size);
  const parity = new Uint16Array(PARITY_WORDS);
  let next = 0;
  const minima = new Uint32Array(MINHASH_COMPONENTS).fill(0xffffffff);
  for (const gram of grams) {
    // A lookup needn't retain grams outside the index. Give these distinct
    // temporary IDs above the largest indexed ID, so none can intersect.
    if (insert && !dictionary.has(gram)) dictionary.set(gram, dictionary.size);
    ids[next] = dictionary.get(gram) ?? dictionary.size + next;
    next++;
    let seed = 0x811c9dc5;
    for (let i = 0; i < gram.length; i++)
      seed = Math.imul(seed ^ gram.charCodeAt(i), 0x01000193);
    parity[(seed >>> 4) % PARITY_WORDS] ^= 1 << (seed & 15);
    for (let lane = 0; lane < MINHASH_COMPONENTS; lane++) {
      let h = seed ^ Math.imul(lane + 1, 0x9e3779b9);
      h = Math.imul(h ^ (h >>> 16), 0x85ebca6b);
      h = Math.imul(h ^ (h >>> 13), 0xc2b2ae35);
      const value = (h ^ (h >>> 16)) >>> 0;
      if (value < minima[lane]) minima[lane] = value;
    }
  }

  // Each of 32 bands proposes candidates independently. A hash collision
  // only costs an extra check against the original trigram sets.
  const keys = new Uint32Array(BANDS);
  for (let i = 0; i < BANDS; i++) {
    let key = 0x811c9dc5;
    for (let j = 0; j < BAND_WIDTH; j++)
      key = Math.imul(key ^ minima[i * BAND_WIDTH + j], 0x01000193);
    keys[i] = key;
  }
  return { row, grams: ids.toSorted(), keys, parity };
}

function passesJaccard(query, candidate) {
  const a = query.grams;
  const b = candidate.grams;
  // |A ∩ B| / (|A| + |B| - |A ∩ B|) ≥ t iff |A ∩ B| ≥ t (|A| + |B|) / (1+t).
  let i = a.length;
  let j = b.length;
  let needed = Math.ceil(
    ((i + j) * JACCARD_THRESHOLD) / (1 + JACCARD_THRESHOLD),
  );
  if (Math.min(i, j) < needed) return false;

  // A bit differing between the two sets proves at least one unmatched
  // trigram. Collisions can only lower this bound. Always verify survivors.
  let allowed = i + j - 2 * needed;
  for (let k = 0; k < PARITY_WORDS; k++) {
    allowed -= popcount[query.parity[k] ^ candidate.parity[k]];
    if (allowed < 0) return false;
  }

  // Merge newest IDs first, so common boilerplate usually comes last. Stop
  // when either set has too few remaining trigrams to reach the threshold.
  while (needed > 0 && i >= needed && j >= needed) {
    const x = a[i - 1];
    const y = b[j - 1];
    if (x >= y) i--;
    if (y >= x) j--;
    if (x === y) needed--;
  }
  return needed === 0;
}

class TrigramIndex {
  dictionary = new Map();

  bands = Array.from({ length: BANDS }, () => new Map());

  sketch(row) {
    return sketch(row, this.dictionary);
  }

  add(entry) {
    for (let i = 0; i < entry.keys.length; i++) {
      const key = entry.keys[i];
      const bucket = this.bands[i].get(key);
      if (bucket) bucket.push(entry);
      else this.bands[i].set(key, [entry]);
    }
  }

  *matches(query, covered) {
    const { keys } = query;
    for (let i = 0; i < keys.length; i++) {
      const bucket = this.bands[i].get(keys[i]);
      if (!bucket) continue;
      for (const entry of bucket) {
        // An entry may share many bands with this query. Check it once.
        if (entry.checked === keys) continue;
        entry.checked = keys;
        if (covered?.has(entry.row)) continue;
        if (passesJaccard(query, entry)) yield entry.row;
      }
    }
  }
}

// Build the buyer index at most once across discovery's seller snapshots.
// Each buyer has one witness, with exact matches taking priority. A seller
// row matching many buyer variants still adds at most one unit of support.
// Buyer rows in `known` already have theirs, so they add no support here.
export function prepareOverlap(buyer) {
  let index;
  return (seller, known = new Set()) => {
    const matched = buyer.difference(known).intersection(seller);
    const covered = known.union(matched);
    const exact = matched.size;
    let support = exact;
    for (const row of seller) {
      if (covered.size === buyer.size) break;
      if (!index) {
        index = new TrigramIndex();
        for (const value of buyer) index.add(index.sketch(value));
      }
      const before = covered.size;
      const query = sketch(row, index.dictionary, false);
      for (const value of index.matches(query, covered)) covered.add(value);
      if (covered.size > before && !matched.has(row)) support++;
    }
    return { exact, covered, support };
  };
}

// The distinct values, those repeated after the first `readable` rows, and
// those with at least one verified earlier neighbor, even when several bands
// or neighbors match.
export function duplicateGroups(rows, readable = 0) {
  const distinct = new Set();
  const repeated = new Set();
  const near = new Set();
  const index = new TrigramIndex();
  for (const [i, row] of rows.entries()) {
    if (distinct.has(row)) {
      if (i >= readable) repeated.add(row);
      continue;
    }
    distinct.add(row);
    const entry = index.sketch(row);
    if (!index.matches(entry).next().done) near.add(row);
    index.add(entry);
  }
  return { distinct, repeated, near };
}
