// The release rule every answer from the room follows. A count leaves only
// when at least K distinct rows stand behind it and at least K others do not,
// so neither side of a group isolates a few rows. discloses() applies it to
// the rows a seller has not cleared for reading.
export const K = 5;
export const SUPPRESSED =
  'Withheld under the five-distinct-row minimum for each group.';

export function requireValid(ok) {
  if (!ok) throw new Error('invalid_request');
}

export function normalize(value, limit, allowBlank = false) {
  requireValid(
    typeof value === 'string' &&
      value.length <= limit &&
      value.isWellFormed() &&
      !value.includes('\0'),
  );
  const text = value
    .normalize('NFKC')
    .toLowerCase()
    .replace(/\s+/gu, ' ')
    .trim();
  requireValid(text.length <= limit && (allowBlank || text.length > 0));
  return text;
}

export function normalizedRows(rows, buyer) {
  requireValid(Array.isArray(rows) && rows.length <= (buyer ? 500 : 10_000));
  if (buyer) requireValid(rows.length > 0);
  const normalized = [];
  let remaining = buyer ? 1_000_000 : 2_000_000;
  for (const row of rows) {
    const text = normalize(row, buyer ? 2000 : 8192);
    remaining -= Math.max(text.length, row.length);
    requireValid(remaining >= 0);
    normalized.push(text);
  }
  return normalized;
}

export function distinctRows(rows, buyer) {
  return new Set(normalizedRows(rows, buyer));
}

export function releasable(count, size) {
  return count >= K && size - count >= K;
}

// A seller's distinct rows. A buyer can read the previews but not the hidden
// ones, and once every row is a preview, the dataset is open.
export function approvedRows({ rows = [], previews = [] }) {
  const all = distinctRows(rows, false);
  const readable = distinctRows(previews, false);
  return {
    all,
    previews: readable,
    hidden: all.difference(readable),
    open: rows.length === previews.length,
  };
}

// A buyer can subtract the previews from a count over all rows. So the rule
// judges the hidden rows alone, and an open dataset has nothing to withhold.
export function discloses({ hidden, open }, group) {
  return open || releasable(group.intersection(hidden).size, hidden.size);
}

export function disclosedSize({ all, hidden, open }) {
  return open || hidden.size >= K ? all.size : null;
}

export function fraction(count, size) {
  return `${count} of ${size} (${((count * 100) / size).toFixed(1)}%)`;
}
