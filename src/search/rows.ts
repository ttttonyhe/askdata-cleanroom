// Rows of text: how they are compared, and how much of a comparison may be told.
import { check, lowerBound, shared, turn } from "../helpers.ts";

/** A text as rows and words are compared, with case, width and spacing aside. */
export const normalize = (text: string): string => text.normalize("NFKC").toLowerCase().replace(/\s+/gu, " ").trim();

/** Normalizes a text from outside the room. Null means that it is malformed, blank or over its limit. */
export function readText(value: string, longest: number, { blank = false } = {}): string | null {
  if (value.length > longest || !value.isWellFormed() || value.includes("\0")) return null;
  const text = normalize(value);
  return text.length <= longest && (blank || text) ? text : null;
}

// A count may leave the room when at least five distinct rows are behind it and five others are not, so that neither
// side of it points at a few rows.
const K = 5;
export const WITHHELD = "Withheld under the five-distinct-row minimum for each group.";

const releasable = (count: number, size: number) => count >= K && size - count >= K;

/** A count as a buyer or a model reads it. Null means withheld. */
export const fraction = (count: number | null, size: number): string =>
  count === null ? WITHHELD : `${count} of ${size} (${((count * 100) / size).toFixed(1)}%)`;

export const LIMITS = {
  buyer: { rows: 500, row: 2_000, all: 1_000_000 },
  seller: { rows: 10_000, row: 8_192, all: 2_000_000 },
};

/**
 * One column of text. The first `readable` rows are open to whoever asks, as a seller's previews are, and the rule
 * above judges the others alone, because a reader can subtract what the open rows add to a count.
 */
export class Column {
  readonly rows: readonly string[];
  readonly previews: readonly string[];
  /** Every distinct value with the index of its first row. */
  readonly values = new Map<string, number>();
  readonly characters: number;
  readonly open: boolean;
  /** How many distinct values only the hidden rows hold. */
  readonly hidden: number;
  /** The number of distinct rows and of repeated ones. Here and in every count, null means withheld. */
  readonly distinct: number | null;
  readonly repeats: number | null;
  /** The index of near rows, built when somebody first asks. */
  readonly neighbors = shared(() => Neighbors.of(this));

  constructor(rows: readonly string[], limits: { rows: number; row: number; all: number }, readable = 0) {
    check(rows.length > 0 && rows.length <= limits.rows);
    let characters = 0;
    let onlyHidden = 0;
    const hidden = new Set<string>();
    const repeated = new Set<string>();
    for (const [at, row] of rows.entries()) {
      const isPreview = at < readable;
      // A review sends previews back as a buyer's rows, so they keep the limit of those.
      const value = readText(row, isPreview ? LIMITS.buyer.row : limits.row);
      check(value !== null);
      characters += Math.max(value.length, row.length);
      check(characters <= limits.all);

      const isNew = !this.values.has(value);
      if (isNew) this.values.set(value, at);
      if (isPreview) continue;
      hidden.add(value);
      if (isNew) onlyHidden += 1;
      else repeated.add(value);
    }

    this.rows = rows;
    this.previews = rows.slice(0, readable);
    this.characters = characters;
    this.open = readable === rows.length;
    this.hidden = onlyHidden;
    this.distinct = this.open || onlyHidden >= K ? this.values.size : null;
    // A hidden row can repeat a preview, and nobody outside can see that it does.
    this.repeats = this.open || releasable(repeated.size, hidden.size) ? rows.length - this.values.size : null;
  }

  /** Whether all of these rows are previews, each sent at most once. */
  hasPreviews(rows: readonly string[]): boolean {
    const left = [...this.previews];
    for (const row of rows) {
      const at = left.indexOf(row);
      if (at < 0) return false;
      left.splice(at, 1);
    }
    return true;
  }

  /** Counts the distinct rows that pass a test. */
  async count(passes: (value: string, at: number) => boolean): Promise<number | null> {
    let all = 0;
    let hidden = 0;
    for (const [value, at] of this.values) {
      await turn();
      if (!passes(value, at)) continue;
      all += 1;
      if (at >= this.previews.length) hidden += 1;
    }
    return this.open || releasable(hidden, this.hidden) ? all : null;
  }

  /** Counts the distinct rows that nearly repeat an earlier one. */
  async nearRepeats(): Promise<number | null> {
    const neighbors = await this.neighbors();
    return this.count((value, at) => neighbors.first(value, at) < at);
  }
}

type Share = { count: number; percent: number };
export type Overlap = { buyerRows: number; exact: Share | null; approximate: Share | null };

/** How many of a buyer's distinct rows a seller's rows repeat, exactly and with near repeats included. */
export async function overlap(buyer: Column, seller: Column): Promise<Overlap> {
  const neighbors = await seller.neighbors();
  const sideOf = (at: number) => (at < seller.previews.length ? "previews" : "hidden");
  // The buyer's rows that a seller's row repeats. A buyer can work out what the previews repeat, so a row that is near
  // to a preview counts on that side.
  const exact = { previews: 0, hidden: 0 };
  const near = { previews: 0, hidden: 0 };
  // The hidden rows behind them.
  const exactRows = new Set<number>();
  const nearRows = new Set<number>();

  for (const value of buyer.values.keys()) {
    await turn();
    const twin = seller.values.get(value);
    const first = Math.min(twin ?? Infinity, neighbors.first(value));
    if (first === Infinity) continue;

    if (twin !== undefined) exact[sideOf(twin)] += 1;
    near[sideOf(first)] += 1;
    if (sideOf(first) === "previews") continue;
    if (twin === undefined) nearRows.add(first);
    else exactRows.add(twin);
  }

  const size = buyer.values.size;
  const tellExact = seller.open || (releasable(exact.hidden, size - exact.previews) && releasable(exact.hidden, seller.hidden));

  // One seller row can be near to many of the buyer's, so the rule judges both. With both shares told, so is their
  // difference, and it needs five of each.
  const moreRows = nearRows.difference(exactRows).size;
  const apart = near.hidden - exact.hidden >= K && moreRows >= K;
  const tellNear =
    seller.open ||
    (releasable(near.hidden, size - near.previews) && releasable(exactRows.size + moreRows, seller.hidden) && (apart || !tellExact));

  const share = ({ previews, hidden }: typeof exact): Share => ({
    count: previews + hidden,
    percent: Number((((previews + hidden) * 100) / size).toFixed(1)),
  });
  return { buyerRows: size, exact: tellExact ? share(exact) : null, approximate: tellNear ? share(near) : null };
}

// Near repeats: MinHash proposes pairs of rows, and the Jaccard similarity of their character trigrams decides.
const COMPONENTS = 128;
const SIMILAR = 0.75;
const BANDS = 32;
const EMPTY = 0xffffffff;
// Above any row index, so that a band key and an index fit in one exact number.
const INDEXES = 2 ** 20;
// The largest base whose cube is still exact, above every character in everyday use.
const CHARACTERS = 208_063;

/**
 * A text's trigrams, the keys that propose its neighbors, and a digest: the number of trigrams, then one parity bit for
 * each character of an average row, which the trigrams flip.
 */
type Sketch = { trigrams: Float64Array; digest: Int32Array; keys: Uint32Array };

function mix(value: number): number {
  let hash = Math.imul(value ^ (value >>> 16), 0x85ebca6b);
  hash = Math.imul(hash ^ (hash >>> 13), 0xc2b2ae35);
  return (hash ^ (hash >>> 16)) >>> 0;
}

/** The distinct trigrams of a text in ascending order, each packed into one number. */
function trigramsOf(text: string): Float64Array {
  const packed = new Float64Array(text.length);
  let length = 0;
  let first = 0;
  let second = 0;
  for (const character of text) {
    const third = (character.codePointAt(0) as number) % CHARACTERS;
    length += 1;
    if (length > 2) packed[length - 3] = (first * CHARACTERS + second) * CHARACTERS + third;
    first = second;
    second = third;
  }
  const sorted = packed.subarray(0, Math.max(0, length - 2)).sort();
  let kept = 0;
  for (const trigram of sorted) if (kept === 0 || trigram !== sorted[kept - 1]) sorted[kept++] = trigram;
  return sorted.slice(0, kept);
}

/**
 * Fast similarity sketching, https://arxiv.org/abs/1704.04370. Every round throws each trigram at one component, and
 * later rounds only fill those still empty, so a few rounds do the work of 128 separate hash functions.
 */
function bandKeys(hashes: Uint32Array): Uint32Array {
  if (!hashes.length) return hashes;
  const lowest = new Uint32Array(COMPONENTS).fill(EMPTY);
  let empty = COMPONENTS;
  for (let round = 0; empty > 0; round += 1) {
    const salt = Math.imul(round, 0x9e3779b9);
    for (let i = 0; i < hashes.length; i += 1) {
      const hash = mix((hashes[i] as number) + salt);
      const component = round < COMPONENTS ? hash % COMPONENTS : round - COMPONENTS;
      const value = round * 2 ** 24 + (hash >>> 8);
      const held = lowest[component] as number;
      if (held === EMPTY) empty -= 1;
      if (value < held) lowest[component] = value;
    }
  }

  const keys = new Uint32Array(BANDS);
  for (let i = 0; i < COMPONENTS; i += 1) keys[i % BANDS] = mix((keys[i % BANDS] as number) ^ (lowest[i] as number));
  return keys;
}

function bitCount(word: number): number {
  let bits = word - ((word >>> 1) & 0x55555555);
  bits = (bits & 0x33333333) + ((bits >>> 2) & 0x33333333);
  return Math.imul((bits + (bits >>> 4)) & 0x0f0f0f0f, 0x01010101) >>> 24;
}

/** How many trigrams only one of two rows has. Past `most` it stops counting. */
function differences(a: Float64Array, b: Float64Array, most: number): number {
  let count = 0;
  let i = 0;
  let j = 0;
  while (i < a.length && j < b.length && count <= most) {
    const x = a[i] as number;
    const y = b[j] as number;
    if (x !== y) count += 1;
    if (x <= y) i += 1;
    if (y <= x) j += 1;
  }
  return count + (a.length - i) + (b.length - j);
}

/**
 * Finds the rows of a column that are near to a text. Each part of the rows' sketches is one array, as separate ones for
 * ten thousand rows would take twice the memory.
 */
class Neighbors {
  readonly #trigrams: Float64Array;
  /** Where the trigrams of each row start. */
  readonly #starts: Uint32Array;
  readonly #digests: Int32Array;
  readonly #digestLength: number;
  readonly #keys: Uint32Array;
  /** For each band, the key of every row joined with the row's index, in ascending order. */
  readonly #bands: readonly Float64Array[];
  readonly #compared: Uint32Array;
  #searches = 0;

  static async of(column: Column): Promise<Neighbors> {
    const neighbors = new Neighbors(column);
    let start = 0;
    for (const [value, at] of column.values) {
      await turn();
      neighbors.#add(value, at, start);
      start += value.length;
    }
    for (const entries of neighbors.#bands) {
      await turn();
      entries.sort();
    }
    return neighbors;
  }

  private constructor({ rows, characters }: Column) {
    this.#trigrams = new Float64Array(characters);
    this.#starts = new Uint32Array(rows.length);
    this.#digestLength = 1 + Math.ceil(characters / rows.length / 32);
    this.#digests = new Int32Array(rows.length * this.#digestLength);
    this.#keys = new Uint32Array(rows.length * BANDS);
    this.#bands = Array.from({ length: BANDS }, () => new Float64Array(rows.length).fill(Infinity));
    this.#compared = new Uint32Array(rows.length);
  }

  #add(text: string, at: number, start: number): void {
    const { trigrams, digest, keys } = this.#sketch(text);
    this.#trigrams.set(trigrams, start);
    this.#starts[at] = start;
    this.#digests.set(digest, at * this.#digestLength);
    this.#keys.set(keys, at * BANDS);
    keys.forEach((key, band) => ((this.#bands[band] as Float64Array)[at] = key * INDEXES + at));
  }

  #sketch(text: string): Sketch {
    const trigrams = trigramsOf(text);
    const hashes = new Uint32Array(trigrams.length);
    const digest = new Int32Array(this.#digestLength);
    digest[0] = trigrams.length;
    for (let i = 0; i < trigrams.length; i += 1) {
      const trigram = trigrams[i] as number;
      const hash = mix((trigram >>> 0) ^ Math.imul(trigram / 2 ** 32, 0x9e3779b1));
      const word = 1 + (hash % (digest.length - 1));
      hashes[i] = hash;
      digest[word] = (digest[word] as number) ^ (1 << (hash >>> 27));
    }
    return { trigrams, digest, keys: bandKeys(hashes) };
  }

  /** The sketch of a row, as it was added. */
  #sketchOf(at: number): Sketch {
    const length = this.#digestLength;
    const digest = this.#digests.subarray(at * length, (at + 1) * length);
    const start = this.#starts[at] as number;
    return {
      trigrams: this.#trigrams.subarray(start, start + (digest[0] as number)),
      digest,
      keys: this.#keys.subarray(at * BANDS, (at + 1) * BANDS),
    };
  }

  #similar({ trigrams, digest }: Sketch, at: number): boolean {
    // Sets at least this similar share t / (1 + t) of their total size, so only so many trigrams may be in one alone.
    const digests = this.#digests;
    const start = at * digest.length;
    const total = trigrams.length + (digests[start] as number);
    const most = total - 2 * Math.ceil((total * SIMILAR) / (1 + SIMILAR));

    // Each differing parity bit proves one such trigram, which settles most pairs without reading their trigrams.
    let proven = 0;
    for (let i = 1; i < digest.length; i += 1) proven += bitCount((digest[i] as number) ^ (digests[start + i] as number));
    return proven <= most && differences(trigrams, this.#sketchOf(at).trigrams, most) <= most;
  }

  /**
   * The index of the first near row, or Infinity. For a row of the column itself, given by its index, only the rows
   * before it count.
   */
  first(text: string, at?: number): number {
    const wanted = at === undefined ? this.#sketch(text) : this.#sketchOf(at);
    const compared = this.#compared;
    const search = ++this.#searches;
    let first = at ?? Infinity;
    for (const [band, key] of wanted.keys.entries()) {
      const entries = this.#bands[band] as Float64Array;
      const start = key * INDEXES;
      for (let i = lowerBound(entries, start); i < entries.length; i += 1) {
        const other = (entries[i] as number) - start;
        if (other >= first || other >= INDEXES) break;
        if (compared[other] === search) continue;
        compared[other] = search;
        if (this.#similar(wanted, other)) first = other;
      }
    }
    return first;
  }
}
