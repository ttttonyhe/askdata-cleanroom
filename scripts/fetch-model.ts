import { createHash } from "node:crypto";
import { createReadStream, createWriteStream } from "node:fs";
import { mkdir, rm } from "node:fs/promises";
import { dirname } from "node:path";
import { Readable, Transform } from "node:stream";
import { pipeline } from "node:stream/promises";
import { fileURLToPath } from "node:url";

// Only the text model's five files, pinned to one commit and checked byte for byte, so the image measures them.
const REPO = "onnx-community/embeddinggemma-2-ONNX";
const COMMIT = "daa72c51243991dfcaf9f9137d2c573d8f7790c0";
const FILES: Record<string, string> = {
  "config.json": "8d011bfe08b5e345bbe0b81e5c6fd02c381920b345b986047bc2a33ce7b90d1d",
  "tokenizer.json": "4d777ef5bdc1aa36227abdfb77c3e49e7b9c892d16e1b6bda41c393504828be4",
  "tokenizer_config.json": "17bd5d6e9364ca49a534e1502076593317c298d4a663623091ed45388f004874",
  "onnx/model_quantized.onnx": "d06edd601f851c633a2519304cbeb8dc6170d7ceb61b436625c17fb9b6e74953",
  "onnx/model_quantized.onnx_data": "278a7ff1248c3618e4bd11a607fc54f7bdc7778854230f3956d3f86bd9db4f3b",
};

const root = fileURLToPath(new URL(`../models/${REPO}/`, import.meta.url));

async function sha256Of(path: string): Promise<string | null> {
  const hash = createHash("sha256");
  try {
    await pipeline(createReadStream(path), hash);
  } catch {
    return null;
  }
  return hash.digest("hex");
}

async function fetchFile(path: string, expected: string): Promise<void> {
  const target = root + path;
  if ((await sha256Of(target)) === expected) return;

  const response = await fetch(`https://huggingface.co/${REPO}/resolve/${COMMIT}/${path}`);
  if (!response.ok || !response.body) throw new Error(`${path}: HTTP ${response.status}`);

  await mkdir(dirname(target), { recursive: true });
  const hash = createHash("sha256");
  const tee = new Transform({
    transform(chunk, _encoding, done) {
      hash.update(chunk);
      done(null, chunk);
    },
  });
  await pipeline(Readable.fromWeb(response.body), tee, createWriteStream(target));

  const actual = hash.digest("hex");
  if (actual !== expected) {
    await rm(target, { force: true });
    throw new Error(`${path}: sha256 ${actual} does not match the pinned ${expected}`);
  }
  console.log(`${path}: ok`);
}

for (const [path, expected] of Object.entries(FILES)) await fetchFile(path, expected);
