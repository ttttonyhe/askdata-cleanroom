import { distinctRows, normalize, requireValid } from './gate.mjs';
import { assess, review } from './quality.mjs';

// The caller supplies one already-authorized snapshot. Nothing in a query
// chooses a URL, opens a connection or changes the snapshot.

function requireShape(input, keys) {
  requireValid(
    Reflect.ownKeys(input).length === keys.length &&
      keys.every((key) => Object.hasOwn(input, key)),
  );
}

function terms(text) {
  const words = [...new Set(text.match(/[\p{L}\p{M}\p{N}]+/gu) ?? [])];
  requireValid(words.length <= 32);
  return words;
}

function publicFields(item) {
  return [
    normalize(item.title, 180, true),
    normalize(item.supplier, 180, true),
    normalize(item.description, 600, true),
  ];
}

function search(catalog, query) {
  const words = terms(query);
  requireValid(!query || words.length);
  const ranked = [];
  let remaining = 8_000_000;
  for (const item of catalog) {
    const fields = publicFields(item);
    remaining -=
      item.id.length + fields.reduce((n, field) => n + field.length, 0);
    requireValid(remaining >= 0);
    let score = 0;
    for (const word of words) {
      const first = fields.findIndex((field) => field.includes(word));
      if (first < 0) {
        score = -1;
        break;
      }
      score += [4, 2, 1][first];
    }
    if (score < 0) continue;
    if (query && fields[0].includes(query)) score += 8;
    ranked.push({ score, item });
  }
  ranked.sort((a, b) => b.score - a.score);
  return {
    total: ranked.length,
    hits: ranked.slice(0, 50).map(({ item }) => ({
      id: item.id,
      title: item.title,
      supplier: item.supplier,
      description: item.description,
      hasRows: Boolean(item.rows?.length),
    })),
  };
}

// Validate the attachment at the room boundary. Only the agent's tools can
// inspect it, and only their released aggregates enter model messages.
function inspectDataset(listings, input, agent, signal) {
  const withSample = Object.hasOwn(input, 'rows');
  requireShape(input, [
    'op',
    'model',
    'datasetId',
    'text',
    'history',
    ...(withSample ? ['rows'] : []),
  ]);
  requireValid(
    typeof input.datasetId === 'string' && input.datasetId.length <= 256,
  );
  normalize(input.text, 1000, withSample);
  requireValid(Array.isArray(input.history) && input.history.length <= 4);
  for (const turn of input.history) {
    requireValid(turn && typeof turn === 'object' && !Array.isArray(turn));
    requireShape(turn, ['question', 'answer']);
    normalize(turn.question, 1000);
    normalize(turn.answer, 1200);
  }
  const item = listings.find((entry) => entry.id === input.datasetId);
  if (!item) return { error: 'dataset_unavailable' };
  if (withSample && !item.rows?.length) return { error: 'no_rows' };
  const sample = withSample ? distinctRows(input.rows, true) : null;
  return agent.inspect(
    item,
    input.text.trim(),
    input.history,
    sample,
    pickModel(agent, input.model),
    signal,
  );
}

// Only a model on the measured list may answer.
function pickModel(agent, id) {
  const model = agent.models.find((offered) => offered.id === id);
  requireValid(model);
  return model;
}

// What the page shows before a search: the session's catalog, the models the
// agent can use, and the model enclave as this room verified it, which the
// browser cannot check itself.
async function roomStatus(catalog, agent) {
  return {
    datasets: catalog.length,
    withRows: catalog.filter((item) => item.rows?.length).length,
    models: agent.models,
    inference: await agent.verify(),
  };
}

// Draws random rows of one dataset or of the buyer's own column and measures
// that whole column, or has the enclave's model review rows of such a draw.
function checkQuality(listings, input, { classify, models }, signal) {
  const draw = input.op === 'quality';
  requireValid(input.source === 'seller' || input.source === 'buyer');
  const seller = input.source === 'seller';
  requireShape(input, [
    'op',
    'source',
    ...(seller ? ['datasetId'] : []),
    ...(draw ? ['size'] : []),
    ...(!draw || !seller ? ['rows'] : []),
  ]);
  const item = listings.find((entry) => entry.id === input.datasetId);
  if (seller) {
    requireValid(item);
    if (!item.rows?.length) return { error: 'no_rows' };
  }
  return draw
    ? assess(item, input, classify)
    : review(item, input, models, signal);
}

// The signal ends the model calls of a buyer who has left.
export function runQuery(catalog, input, services, signal) {
  requireValid(Array.isArray(catalog) && catalog.length <= 10_000);
  requireValid(
    input &&
      typeof input === 'object' &&
      !Array.isArray(input) &&
      [Object.prototype, null].includes(Object.getPrototypeOf(input)),
  );
  const ids = new Set();
  for (const item of catalog) {
    requireValid(
      item &&
        typeof item.id === 'string' &&
        item.id.length <= 256 &&
        item.id.trim() &&
        !ids.has(item.id),
    );
    ids.add(item.id);
  }
  if (input.op === 'search') {
    requireShape(input, ['op', 'text']);
    return search(catalog, normalize(input.text, 1000, true));
  }
  // Even a broader organization grant must not expose private placements
  // to the public-index agent or its model.
  const listings = catalog.filter(({ id }) =>
    /^(?:product|combined|demo)_/.test(id),
  );
  if (input.op === 'quality' || input.op === 'review')
    return checkQuality(listings, input, services, signal);
  const { agent } = services;
  if (input.op === 'inspect')
    return inspectDataset(listings, input, agent, signal);
  if (input.op === 'status') {
    requireShape(input, ['op']);
    return roomStatus(listings, agent);
  }
  requireValid(input.op === 'agent');
  requireShape(input, ['op', 'model', 'text']);
  normalize(input.text, 1000);
  return agent.run(
    listings,
    input.text.trim(),
    pickModel(agent, input.model),
    signal,
  );
}
