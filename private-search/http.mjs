import { readFileSync } from 'node:fs';

import { loadClassifier } from './classifier.mjs';
import { createIndexAgent } from './index-agent.mjs';
import { createRoom } from './room.mjs';

const MAX_BODY = 12 * 1024 * 1024;

async function read(req) {
  const chunks = [];
  let size = 0;
  for await (const chunk of req) {
    size += chunk.length;
    if (size > MAX_BODY) throw new Error('too_large');
    chunks.push(chunk);
  }
  return JSON.parse(Buffer.concat(chunks).toString('utf8'));
}

// The shim terminates EHBP, so these bodies arrive in plaintext inside the
// enclave. src/main.ts hands this handler POST /api/room from buyers and
// POST /api/provision from sellers. The trust policy is measured with the image,
// and so is the list of models, which src/models.ts shares with Ask (TEE).
export function createPrivateSearch(models) {
  const policy = JSON.parse(
    readFileSync(new URL('./policy.json', import.meta.url), 'utf8'),
  );
  if (!policy.origin.startsWith('https://'))
    throw new Error('HTTPS origin required');
  const room = createRoom(policy, Date.now, {
    agent: createIndexAgent({ models }),
    classify: loadClassifier(),
    models,
  });
  setInterval(room.prune, 30000).unref();
  let active = 0;
  return async function handle(req, res) {
    res.setHeader('Cache-Control', 'no-store');
    res.setHeader('Content-Type', 'application/json');
    res.setHeader('X-Content-Type-Options', 'nosniff');
    const reply = (status, value) => {
      res.writeHead(status);
      res.end(JSON.stringify(value));
    };
    const refuse = () => reply(400, { error: 'request_refused' });
    const buyer = req.url === '/api/room';
    if (!buyer && req.url !== '/api/provision') return refuse();
    if (req.headers.origin && req.headers.origin !== policy.origin)
      return refuse();
    if (
      req.method !== 'POST' ||
      !/^application\/json(?:;|$)/i.test(req.headers['content-type'] ?? '') ||
      Number(req.headers['content-length']) > MAX_BODY ||
      active >= 6
    )
      return refuse();
    active++;
    // A buyer who leaves frees the slot and stops paying for model calls.
    const gone = new AbortController();
    res.once('close', () => gone.abort());
    try {
      const body = await read(req);
      reply(
        200,
        buyer ? await room.handle(body, gone.signal) : room.provision(body),
      );
    } catch {
      refuse();
    } finally {
      active--;
    }
  };
}
