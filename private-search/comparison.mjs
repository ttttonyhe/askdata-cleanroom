import { K, releasable } from './gate.mjs';
import { prepareOverlap } from './minhash.mjs';

// Only this projection is safe to give to the inspector and its model. Null
// coverage means withheld, never zero. Approximate includes exact.
export function compareDistinct(buyer, { all, previews, hidden, open }) {
  if (!all.size)
    return {
      available: false,
      buyerRows: buyer.size,
      exact: null,
      approximate: null,
    };
  // A buyer can work out what the previews match. So the rule judges what the
  // hidden rows add, among the buyer rows the previews leave open.
  const overlap = prepareOverlap(buyer);
  const known = overlap(previews).covered;
  const { exact, covered, support } = overlap(hidden, known);
  const added = covered.size - known.size;
  const hiddenExact = buyer.intersection(hidden).size;
  const showExact =
    open ||
    (releasable(hiddenExact, buyer.difference(previews).size) &&
      releasable(hiddenExact, hidden.size));
  // Do not disclose an approximate match supported by just one seller row
  // repeated across many distinct buyer rows. Releasing both fractions also
  // releases their difference.
  const showCovered =
    open ||
    (releasable(added, buyer.size - known.size) &&
      releasable(support, hidden.size) &&
      (!showExact || (added - hiddenExact >= K && support - exact >= K)));
  const coverage = (count) => ({
    count,
    percent: Number(((count * 100) / buyer.size).toFixed(1)),
  });
  return {
    available: true,
    buyerRows: buyer.size,
    exact: showExact ? coverage(buyer.intersection(all).size) : null,
    approximate: showCovered ? coverage(covered.size) : null,
  };
}
