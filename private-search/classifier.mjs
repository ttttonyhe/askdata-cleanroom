import { readFileSync } from 'node:fs';

// DCLM's open quality classifier, a fastText model over words and word pairs.
// fetch-classifier.mjs reduces it to one number for each word and pair bucket.
export const TABLE = new URL('./models/dclm-quality.bin', import.meta.url);
export const PAIRS = 2_000_000;

const encoder = new TextEncoder();
// fastText's own separators, plus the line breaks DCLM turns into spaces.
// eslint-disable-next-line no-control-regex
const SEPARATORS = /[ \n\r\t\v\f\0\x1c-\x1e\x85\u2028\u2029]+/;
const END_OF_TEXT = '</s>';

// 32-bit FNV-1a, except that fastText sign-extends each byte first.
export function hashWord(bytes) {
  let hash = 0x811c9dc5;
  for (const byte of bytes)
    hash = Math.imul(hash ^ ((byte << 24) >> 24), 0x01000193);
  return hash;
}

function hashPair(first, second) {
  const hash = BigInt(first) * 116049371n + BigInt(second);
  return Number(BigInt.asUintN(64, hash) % BigInt(PAIRS));
}

function indexOf(sorted, value) {
  let low = 0;
  let high = sorted.length;
  while (low < high) {
    const middle = (low + high) >>> 1;
    if (sorted[middle] < value) low = middle + 1;
    else high = middle;
  }
  return sorted[low] === value ? low : -1;
}

// Returns a function from a text to the model's probability that it is high
// quality. The table holds the sorted word hashes, then a half-precision score
// for each word and each pair bucket.
export function loadClassifier(table = TABLE) {
  const { buffer, byteOffset, length } = readFileSync(table);
  const words = (length - 2 * PAIRS) / 6;
  const hashes = new Uint32Array(buffer, byteOffset, words);
  const scores = new Float16Array(buffer, byteOffset + 4 * words, words);
  const pairs = new Float16Array(buffer, byteOffset + 6 * words, PAIRS);

  return function classify(text) {
    const tokens = [...text.split(SEPARATORS).filter(Boolean), END_OF_TEXT];
    const hashed = tokens.map((token) => hashWord(encoder.encode(token)));
    let sum = 0;
    let features = 0;
    for (const [i, hash] of hashed.entries()) {
      const word = indexOf(hashes, hash >>> 0);
      if (word >= 0) {
        sum += scores[word];
        features++;
      }
      if (i + 1 < hashed.length) {
        sum += pairs[hashPair(hash, hashed[i + 1])];
        features++;
      }
    }
    return 1 / (1 + Math.exp(-sum / features));
  };
}
