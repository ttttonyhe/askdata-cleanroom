import { createPublicKey, randomBytes, verify } from 'node:crypto';

import { runQuery } from './engine.mjs';

function check(ok) {
  if (!ok) throw new Error('request_refused');
}

function publicKey(encoded) {
  const key = createPublicKey({
    key: Buffer.from(encoded, 'base64'),
    format: 'der',
    type: 'spki',
  });
  check(
    key.asymmetricKeyType === 'ed25519' &&
      key.export({ format: 'der', type: 'spki' }).toString('base64') ===
        encoded,
  );
  return key;
}

function validId(value) {
  return (
    typeof value === 'string' &&
    /^(?:combined|product|placement|demo)_[a-f0-9]{64}$/.test(value)
  );
}

// Signatures cover the exact UTF-8 bytes, including purpose and audience.
// No strings from an invalid envelope are used as log or error messages.
function readSigned({ payload, signature }, key, kind, origin, now) {
  check(
    typeof payload === 'string' &&
      typeof signature === 'string' &&
      signature.length === 86,
  );
  const bytes = Buffer.from(signature, 'base64url');
  check(
    bytes.toString('base64url') === signature &&
      verify(null, Buffer.from(payload), key, bytes),
  );
  const claim = JSON.parse(payload);
  check(
    claim.kind === kind &&
      claim.aud === origin &&
      Number.isSafeInteger(claim.iat),
  );
  check(claim.iat <= now + 5000 && now - claim.iat < 60000);
  return claim;
}

function metadata(item) {
  const { id, title, supplier, description } = item;
  check(
    validId(id) &&
      typeof title === 'string' &&
      title.length > 0 &&
      title.length <= 180,
  );
  check(typeof supplier === 'string' && supplier.length <= 180);
  check(typeof description === 'string' && description.length <= 600);
  // A web-issued grant never supplies rows or a remote retrieval location.
  check(Object.keys(item).length === 4);
  return { id, title, supplier, description };
}

export function createRoom(policy, clock, services) {
  const { origin } = policy;
  check(new URL(origin).origin === origin);
  const issuer = publicKey(policy.issuer);
  const sellers = new Map();
  for (const [id, encoded] of Object.entries(policy.sellers)) {
    check(validId(id) && encoded !== policy.issuer);
    sellers.set(id, publicKey(encoded));
  }
  const sessions = new Map();
  const snapshots = new Map();
  const used = new Map();
  const prune = () => {
    const now = clock();
    for (const [k, v] of sessions) if (v.until <= now) sessions.delete(k);
    for (const [k, v] of used) if (v <= now) used.delete(k);
    for (const [k, v] of snapshots) if (v.until <= now) snapshots.delete(k);
  };

  // Seller signs and sends a complete snapshot independently of buyer activity.
  // Higher revisions replace the previous one. An empty snapshot revokes it.
  function provision(body) {
    prune();
    const key = sellers.get(body.id);
    check(key);
    const now = clock();
    const grant = readSigned(body, key, 'seller-v1', origin, now);
    const { id, rows, reviewIndices = [] } = grant;
    check(id === body.id && Array.isArray(rows) && rows.length <= 10000);
    check(!snapshots.has(id) || snapshots.get(id).iat < grant.iat);
    let chars = 0;
    for (const row of rows) {
      check(
        typeof row === 'string' &&
          row.trim() &&
          row.length <= 8192 &&
          row.isWellFormed() &&
          !row.includes('\0'),
      );
      const normalized = row
        .normalize('NFKC')
        .toLowerCase()
        .replace(/\s+/gu, ' ')
        .trim();
      check(normalized.length > 0 && normalized.length <= 8192);
      chars += Math.max(row.length, normalized.length);
    }
    check(chars <= 2000000);
    // Only the seller may authorize verbatim display and model review.
    // An aggregate-only grant has no review pool.
    check(
      Array.isArray(reviewIndices) &&
        reviewIndices.length <= 200 &&
        new Set(reviewIndices).size === reviewIndices.length,
    );
    const previews = reviewIndices.map((index) => {
      check(Number.isSafeInteger(index) && index >= 0 && index < rows.length);
      const row = rows[index];
      check(
        row.length <= 2000 &&
          row.normalize('NFKC').toLowerCase().length <= 2000,
      );
      return row;
    });
    const total = [...snapshots.values()].reduce(
      (sum, item) => sum + item.chars,
      0,
    );
    check(total - (snapshots.get(id)?.chars ?? 0) + chars <= 32000000);
    const cleared = new Set(reviewIndices);
    snapshots.set(id, {
      // The previews come first, so what one of them counts as never depends
      // on a row that a buyer cannot read.
      rows: [...previews, ...rows.filter((_, i) => !cleared.has(i))],
      previews,
      chars,
      iat: grant.iat,
      until: grant.iat + 3600000,
    });
    return { accepted: true };
  }

  function handle(body, signal) {
    prune();
    const now = clock();
    if (body.grant) {
      check(Object.keys(body).length === 1);
      const grant = readSigned(body.grant, issuer, 'catalog-v1', origin, now);
      check(
        typeof grant.jti === 'string' &&
          /^[a-f0-9]{32}$/.test(grant.jti) &&
          !used.has(grant.jti),
      );
      check(Array.isArray(grant.catalog) && grant.catalog.length <= 1500);
      const catalog = grant.catalog.map(metadata);
      check(new Set(catalog.map((item) => item.id)).size === catalog.length);
      const token = randomBytes(32).toString('hex');
      const until = grant.iat + 600000;
      used.set(grant.jti, until);
      // Anyone may open the public page, so a full room drops its oldest
      // session instead of locking everyone out. That buyer's next request
      // reads session_expired, which the page answers with a fresh grant.
      if (sessions.size >= 48) sessions.delete(sessions.keys().next().value);
      sessions.set(token, { catalog, until, remaining: 120 });
      return { token, until };
    }
    check(
      Object.keys(body).length === 2 &&
        Object.hasOwn(body, 'input') &&
        typeof body.token === 'string' &&
        /^[a-f0-9]{64}$/.test(body.token),
    );
    const session = sessions.get(body.token);
    // This encrypted control response guarantees the query has not run. It
    // covers timeouts, exhausted grants and lost state after a room restart.
    if (!session) return { error: 'session_expired' };
    if (--session.remaining === 0) sessions.delete(body.token);
    const catalog = session.catalog.map((item) => {
      const snapshot = snapshots.get(item.id);
      if (!snapshot?.rows.length) return item;
      const { rows, previews } = snapshot;
      return { ...item, rows, previews };
    });
    return runQuery(catalog, body.input, services, signal);
  }
  return { provision, handle, prune };
}
