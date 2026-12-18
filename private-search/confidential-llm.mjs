import { randomBytes } from 'node:crypto';

export const TINFOIL_INFERENCE = Object.freeze({
  enclaveURL: 'https://inference.tinfoil.sh',
  configRepo: 'tinfoilsh/confidential-model-router',
  baseURL: 'https://inference.tinfoil.sh/v1/chat/completions',
  model: 'gpt-oss-120b',
});

/**
 * TEE-to-TEE attested client for Tinfoil's confidential model router.
 * Verifies the router enclave's hardware attestation before any prompt leaves
 * this enclave, and encrypts requests directly to its HPKE key.
 * Never logs prompts, errors, or model outputs.
 */
export function createTinfoilInference(options = {}) {
  const apiKey =
    typeof options.apiKey === 'string' ? options.apiKey.trim() : '';
  const model = options.model || TINFOIL_INFERENCE.model;
  const { configRepo, enclaveURL, baseURL } = TINFOIL_INFERENCE;
  const host = new URL(enclaveURL).host;
  const timeoutMs = Number.isInteger(options.timeoutMs)
    ? options.timeoutMs
    : 15000;
  let clientPromise = null;

  async function attest() {
    clientPromise ??= (async () => {
      const SecureClient =
        options.SecureClientClass ?? (await import('tinfoil')).SecureClient;
      // The SDK calls ready() again before retrying a rotated encryption key.
      // Enforce the same router identity on that path as on the initial call.
      class RouterClient extends SecureClient {
        async ready() {
          await super.ready();
          checkedDocument(this);
        }
      }
      return new RouterClient({
        enclaveURL,
        configRepo,
        transport: 'ehbp',
        userCacheSecret: randomBytes(32).toString('hex'),
      });
    })();
    const client = await clientPromise;
    let timer;
    try {
      await Promise.race([
        client.ready(),
        new Promise((_, reject) => {
          timer = setTimeout(
            () => reject(new Error('attestation_timeout')),
            timeoutMs,
          );
        }),
      ]);
      return proof(client);
    } finally {
      clearTimeout(timer);
    }
  }

  function checkedDocument(client) {
    const doc = client.getVerificationDocument?.();
    if (
      !doc ||
      doc.securityVerified !== true ||
      doc.configRepo !== configRepo ||
      doc.enclaveHost !== host ||
      typeof doc.enclaveFingerprint !== 'string' ||
      !/^[a-f0-9]{96}$/i.test(doc.enclaveFingerprint) ||
      (doc.codeFingerprint && doc.codeFingerprint !== doc.enclaveFingerprint) ||
      !doc.hpkePublicKey
    ) {
      client.reset?.();
      throw new Error('attestation_rejected');
    }
    return doc;
  }

  function proof(client) {
    const doc = checkedDocument(client);
    const steps = Object.entries(doc.steps ?? {});
    return {
      client,
      verification: {
        attested: true,
        mode: 'tinfoil-attested-llm',
        model,
        repo: configRepo,
        host: doc.enclaveHost,
        measurement: doc.enclaveFingerprint,
        // Shown as proof to the buyer. Older routers omit some of these.
        release: doc.releaseTag ?? null,
        releaseDigest: doc.releaseDigest ?? null,
        codeMeasurement: doc.codeFingerprint ?? null,
        encryptionKey: doc.hpkePublicKey,
        steps: steps.length
          ? Object.fromEntries(
              steps.map(([name, step]) => [name, step?.status]),
            )
          : null,
      },
    };
  }

  // A failed check or a dropped connection must attest again next time.
  async function verify() {
    if (!apiKey) throw new Error('model_key_missing');
    try {
      return await attest();
    } catch (error) {
      clientPromise = null;
      throw error;
    }
  }

  // One chat completion, encrypted to the router enclave verified just before.
  // Any failure drops the client, so the next call attests the router again.
  async function chat(body, ms = timeoutMs) {
    const { client } = await verify();
    try {
      const response = await client.fetch(baseURL, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          Authorization: `Bearer ${apiKey}`,
        },
        body: JSON.stringify({ ...body, model }),
        redirect: 'error',
        signal: AbortSignal.timeout(ms),
      });
      if (!response.ok) throw new Error('model_refused');
      return {
        data: await response.json(),
        verification: proof(client).verification,
      };
    } catch (error) {
      clientPromise = null;
      throw error;
    }
  }

  return { verify, chat };
}
