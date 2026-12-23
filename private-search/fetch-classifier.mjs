// Builds models/dclm-quality.bin from DCLM's fastText quality classifier
// (mlfoundations/fasttext-oh-eli5 on Hugging Face, MIT License).
//
// The original holds a 100-number vector for each word and word-pair bucket,
// 2.4 GB in all. It averages the vectors of a text and compares two outputs, so
// each vector counts only through its product with the difference between the
// two output vectors. That product is one number, and 27 MB hold them all.
import { existsSync, mkdirSync, renameSync, writeFileSync } from 'node:fs';
import { setTimeout } from 'node:timers/promises';

import { hashWord, loadClassifier, PAIRS, TABLE } from './classifier.mjs';

const MODEL =
  'https://huggingface.co/mlfoundations/fasttext-oh-eli5/resolve/' +
  'cd8b714a90f2dbcd3b02cf5fc972e5d7c7f4f107/' +
  'openhermes_reddit_eli5_vs_rw_v2_bigram_200k_train.bin';

// The pinned file's layout: a header, the dictionary, the input vectors and the
// two output vectors. A 17-byte header comes before each matrix.
const SIZE = 2_387_190_433;
const WORDS = 3_777_339;
const DIMENSIONS = 100;
const ROW = DIMENSIONS * 4;
const DICTIONARY = 92;
const OUTPUT = SIZE - 2 * ROW;
const INPUT = OUTPUT - 17 - (WORDS + PAIRS) * ROW;

const STREAMS = 8;
const ATTEMPTS = 6;

// Scores from the official fastText program, for the finished table.
const KNOWN = [
  [
    'Photosynthesis is the process by which plants turn sunlight, water and carbon dioxide into sugar and oxygen.',
    0.9865,
  ],
  [
    'Les plantes utilisent la lumière du soleil pour fabriquer du sucre.',
    0.997,
  ],
  ['解释一下为什么天空是蓝色的。', 0.0095],
  ['click here buy cheap viagra online best price free shipping!!!', 0],
];

// Yields the bytes from `start` up to `end`. A dropped connection resumes where
// it stopped.
async function* download(start, end) {
  let failures = 0;
  while (start < end) {
    const from = start;
    try {
      const response = await fetch(MODEL, {
        headers: { Range: `bytes=${start}-${end - 1}` },
      });
      if (response.status !== 206) throw new Error(`HTTP ${response.status}`);
      for await (const chunk of response.body) {
        start += chunk.length;
        yield chunk;
      }
      if (start === from) throw new Error('Empty reply');
    } catch (error) {
      if (++failures === ATTEMPTS) throw error;
      await setTimeout(2000 * failures);
    }
  }
}

async function read(start, end) {
  const chunks = [];
  for await (const chunk of download(start, end)) chunks.push(chunk);
  return Buffer.concat(chunks);
}

// Each entry is a word, a zero byte, its count and its type. The two labels
// follow the words.
function readDictionary(bytes) {
  const hashes = new Uint32Array(WORDS);
  let at = 0;
  for (let i = 0; i < WORDS; i++) {
    const end = bytes.indexOf(0, at);
    hashes[i] = hashWord(bytes.subarray(at, end));
    at = end + 10;
  }
  const labels = bytes.toString('latin1', at).match(/__label__\w+/g);
  if (labels?.join() !== '__label__cc,__label__hq')
    throw new Error('Unexpected dictionary');
  return hashes;
}

async function scoreRows(first, last, direction, scores) {
  let row = first;
  let rest = Buffer.alloc(0);
  for await (const chunk of download(INPUT + first * ROW, INPUT + last * ROW)) {
    const bytes = Buffer.concat([rest, chunk]);
    const whole = bytes.length - (bytes.length % ROW);
    const values = new Float32Array(whole / 4);
    bytes.copy(Buffer.from(values.buffer), 0, 0, whole);
    for (let at = 0; at < values.length; at += DIMENSIONS) {
      let sum = 0;
      for (let i = 0; i < DIMENSIONS; i++) sum += values[at + i] * direction[i];
      scores[row++] = sum;
    }
    rest = bytes.subarray(whole);
  }
}

// The table finds a word by its 32-bit hash alone. Where fastText would tell
// two words with one hash apart, the first gives its score to both. That is
// 1,917 of 3,777,339 words.
function pack(hashes, scores) {
  const order = new BigUint64Array(WORDS);
  for (const [i, hash] of hashes.entries())
    order[i] = (BigInt(hash) << 32n) | BigInt(i);
  order.sort();
  const kept = [];
  for (const entry of order) {
    const i = Number(entry & 0xffffffffn);
    if (hashes[i] !== hashes[kept.at(-1)]) kept.push(i);
  }
  return Buffer.concat(
    [
      Uint32Array.from(kept, (i) => hashes[i]),
      Float16Array.from(kept, (i) => scores[i]),
      Float16Array.from(scores.subarray(WORDS)),
    ].map(({ buffer }) => Buffer.from(buffer)),
  );
}

async function build() {
  const [dictionary, output] = await Promise.all([
    read(DICTIONARY, INPUT - 17),
    read(OUTPUT, SIZE),
  ]);
  const hashes = readDictionary(dictionary);
  const direction = Array.from(
    { length: DIMENSIONS },
    (_, i) => output.readFloatLE(ROW + i * 4) - output.readFloatLE(i * 4),
  );

  const rows = WORDS + PAIRS;
  const scores = new Float32Array(rows);
  const share = Math.ceil(rows / STREAMS);
  await Promise.all(
    Array.from({ length: STREAMS }, (_, i) =>
      scoreRows(i * share, Math.min((i + 1) * share, rows), direction, scores),
    ),
  );

  const draft = new URL(TABLE.href + '.part');
  mkdirSync(new URL('.', TABLE), { recursive: true });
  writeFileSync(draft, pack(hashes, scores));
  const classify = loadClassifier(draft);
  for (const [text, score] of KNOWN) {
    if (Math.abs(classify(text) - score) > 0.005)
      throw new Error('The table does not reproduce the original scores');
  }
  renameSync(draft, TABLE);
}

if (existsSync(TABLE)) {
  console.log('The DCLM quality classifier is already here.');
} else {
  console.log('Downloading the DCLM quality classifier, 2.4 GB.');
  await build();
  console.log('Saved the DCLM quality classifier, 27 MB.');
}
