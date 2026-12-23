// DCLM's open quality classifier, a fastText model over words and word pairs. scripts/fetch-models.ts reduces it to a
// table with one number for every word and every bucket of pairs.
import { readFileSync } from "node:fs";
import { lowerBound } from "../helpers.ts";

export const TABLE = new URL("../../models/dclm-quality.bin", import.meta.url);
export const PAIRS = 2_000_000;

// fastText's own separators, plus the line breaks DCLM turns into spaces.
// eslint-disable-next-line no-control-regex
const SEPARATORS = /[ \n\r\t\v\f\0\x1c-\x1e\x85\u2028\u2029]+/;
const END_OF_TEXT = "</s>";

/** 32-bit FNV-1a, except that fastText sign-extends each byte first. */
export function hashWord(bytes: Uint8Array): number {
  let hash = 0x811c9dc5;
  for (const byte of bytes) hash = Math.imul(hash ^ ((byte << 24) >> 24), 0x01000193);
  return hash;
}

function hashPair(first: number, second: number): number {
  return Number(BigInt.asUintN(64, BigInt(first) * 116_049_371n + BigInt(second)) % BigInt(PAIRS));
}

/** Reads a table of sorted word hashes, then a half-precision score for each word and for each bucket of pairs. */
export function loadClassifier(table = TABLE): (text: string) => number {
  const { buffer, byteOffset, length } = readFileSync(table);
  const words = (length - 2 * PAIRS) / 6;
  const hashes = new Uint32Array(buffer, byteOffset, words);
  const scores = new Float16Array(buffer, byteOffset + 4 * words, words);
  const pairs = new Float16Array(buffer, byteOffset + 6 * words, PAIRS);

  /** The model's probability that a text is of high quality. */
  return function classify(text) {
    const tokens = [...text.split(SEPARATORS).filter(Boolean), END_OF_TEXT];
    let sum = 0;
    let features = 0;
    let previous: number | null = null;
    for (const token of tokens) {
      const hash = hashWord(Buffer.from(token));
      const word = lowerBound(hashes, hash >>> 0);
      if (hashes[word] === hash >>> 0) {
        sum += scores[word] as number;
        features += 1;
      }
      if (previous !== null) {
        sum += pairs[hashPair(previous, hash)] as number;
        features += 1;
      }
      previous = hash;
    }
    return 1 / (1 + Math.exp(-sum / features));
  };
}
