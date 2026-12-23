// Fetches the two models that the image carries into models/. Each comes from one pinned commit of its repository.
import { createHash } from "node:crypto";
import { createReadStream, createWriteStream, existsSync } from "node:fs";
import { mkdir, rename, rm, writeFile } from "node:fs/promises";
import { pipeline } from "node:stream/promises";
import { setTimeout } from "node:timers/promises";
import { hashWord, loadClassifier, PAIRS, TABLE } from "../src/search/classifier.ts";

const HUB = "https://huggingface.co";
const ATTEMPTS = 6;

const EMBEDDER = "onnx-community/embeddinggemma-2-ONNX";
const EMBEDDER_COMMIT = "daa72c51243991dfcaf9f9137d2c573d8f7790c0";
// The text model alone, with the SHA-256 of each file.
const EMBEDDER_FILES = {
  "config.json": "8d011bfe08b5e345bbe0b81e5c6fd02c381920b345b986047bc2a33ce7b90d1d",
  "tokenizer.json": "4d777ef5bdc1aa36227abdfb77c3e49e7b9c892d16e1b6bda41c393504828be4",
  "tokenizer_config.json": "17bd5d6e9364ca49a534e1502076593317c298d4a663623091ed45388f004874",
  "onnx/model_quantized.onnx": "d06edd601f851c633a2519304cbeb8dc6170d7ceb61b436625c17fb9b6e74953",
  "onnx/model_quantized.onnx_data": "278a7ff1248c3618e4bd11a607fc54f7bdc7778854230f3956d3f86bd9db4f3b",
};

const CLASSIFIER =
  "mlfoundations/fasttext-oh-eli5/resolve/cd8b714a90f2dbcd3b02cf5fc972e5d7c7f4f107/openhermes_reddit_eli5_vs_rw_v2_bigram_200k_train.bin";
// Its layout: a header, the dictionary, a vector for each word and pair, and two output vectors. 17 bytes precede each matrix.
const SIZE = 2_387_190_433;
const WORDS = 3_777_339;
const DIMS = 100;
const ROW = DIMS * 4;
const DICTIONARY = 92;
const OUTPUT = SIZE - 2 * ROW;
const INPUT = OUTPUT - 17 - (WORDS + PAIRS) * ROW;
const STREAMS = 8;
// What the official fastText program says about four texts.
const KNOWN_SCORES = {
  "Photosynthesis is the process by which plants turn sunlight, water and carbon dioxide into sugar and oxygen.": 0.9865,
  "Les plantes utilisent la lumière du soleil pour fabriquer du sucre.": 0.997,
  "解释一下为什么天空是蓝色的。": 0.0095,
  "click here buy cheap viagra online best price free shipping!!!": 0,
};

for (const [path, sha256] of Object.entries(EMBEDDER_FILES)) await fetchFile(path, sha256);
if (!existsSync(TABLE)) await buildClassifier();
console.log("both models are in place");

async function fetchFile(path: string, sha256: string): Promise<void> {
  const target = new URL(`../models/${EMBEDDER}/${path}`, import.meta.url);
  if (existsSync(target) && (await hashOf(target)) === sha256) return;

  await mkdir(new URL(".", target), { recursive: true });
  await pipeline(download(`${EMBEDDER}/resolve/${EMBEDDER_COMMIT}/${path}`), createWriteStream(target));
  if ((await hashOf(target)) === sha256) return;
  await rm(target);
  throw new Error(`${path} is not the pinned file`);
}

async function hashOf(file: URL): Promise<string> {
  const hash = createHash("sha256");
  await pipeline(createReadStream(file), hash);
  return hash.digest("hex");
}

/** The bytes of a file from `start` up to `end`. A dropped connection resumes where it stopped. */
async function* download(path: string, start = 0, end = Infinity): AsyncGenerator<Uint8Array> {
  for (let failures = 0; start < end; ) {
    const from = start;
    try {
      const response = await fetch(`${HUB}/${path}`, { headers: { range: `bytes=${start}-${end === Infinity ? "" : end - 1}` } });
      const size = Number(response.headers.get("content-range")?.split("/")[1]);
      if (response.status !== 206 || !response.body || !size) throw new Error(`${path}: HTTP ${response.status}`);
      end = Math.min(end, size);
      for await (const chunk of response.body) {
        start += chunk.length;
        yield chunk;
      }
      if (start === from) throw new Error(`${path}: empty reply`);
    } catch (error) {
      failures += 1;
      if (failures === ATTEMPTS) throw error;
      await setTimeout(2000 * failures);
    }
  }
}

/**
 * Reduces DCLM's fastText classifier (MIT license) from 2.4 GB to 27 MB. It averages the vectors of a text's words and
 * pairs and compares two outputs, so a vector counts only through its product with the difference between the outputs.
 */
async function buildClassifier(): Promise<void> {
  const [dictionary, outputs] = await Promise.all([read(DICTIONARY, INPUT - 17), read(OUTPUT, SIZE)]);
  const direction = Float64Array.from({ length: DIMS }, (_, i) => outputs.readFloatLE(ROW + i * 4) - outputs.readFloatLE(i * 4));

  const scores = new Float32Array(WORDS + PAIRS);
  const share = Math.ceil(scores.length / STREAMS);
  await Promise.all(Array.from({ length: STREAMS }, (_, i) => scoreVectors(scores.subarray(i * share, (i + 1) * share), i * share, direction)));

  // Where fastText would tell two words with one hash apart, the first gives its score to both: 1,917 of the words.
  const scoreOf = new Map<number, number>();
  for (const [word, hash] of hashWords(dictionary).entries()) if (!scoreOf.has(hash)) scoreOf.set(hash, scores[word] as number);
  const hashes = Uint32Array.from(scoreOf.keys()).sort();
  const table = [hashes, Float16Array.from(hashes, (hash) => scoreOf.get(hash) as number), Float16Array.from(scores.subarray(WORDS))];

  const draft = new URL(`${TABLE.href}.part`);
  await writeFile(draft, Buffer.concat(table.map(({ buffer }) => Buffer.from(buffer))));
  const classify = loadClassifier(draft);
  for (const [text, score] of Object.entries(KNOWN_SCORES)) {
    if (Math.abs(classify(text) - score) > 0.005) throw new Error("the table does not reproduce the original scores");
  }
  await rename(draft, TABLE);
}

async function read(start: number, end: number): Promise<Buffer> {
  return Buffer.concat(await Array.fromAsync(download(CLASSIFIER, start, end)));
}

/** An entry of the dictionary is a word, a zero byte, its count and its type. The two labels follow the words. */
function hashWords(dictionary: Buffer): Uint32Array {
  let at = 0;
  const hashes = Uint32Array.from({ length: WORDS }, () => {
    const end = dictionary.indexOf(0, at);
    const hash = hashWord(dictionary.subarray(at, end));
    at = end + 10;
    return hash;
  });
  const labels = dictionary.toString("latin1", at).match(/__label__\w+/g);
  if (labels?.join() !== "__label__cc,__label__hq") throw new Error("the dictionary is not the expected one");
  return hashes;
}

/** Fills `scores` with the products of the vectors from row `first` on, while they stream in. */
async function scoreVectors(scores: Float32Array, first: number, direction: Float64Array): Promise<void> {
  let row = 0;
  let rest = Buffer.alloc(0);
  for await (const chunk of download(CLASSIFIER, INPUT + first * ROW, INPUT + (first + scores.length) * ROW)) {
    rest = Buffer.concat([rest, chunk]);
    let start = 0;
    for (; start + ROW <= rest.length; start += ROW) {
      let sum = 0;
      for (let i = 0; i < DIMS; i += 1) sum += (direction[i] as number) * rest.readFloatLE(start + i * 4);
      scores[row++] = sum;
    }
    rest = rest.subarray(start);
  }
}
