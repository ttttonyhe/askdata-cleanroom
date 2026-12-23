// Keep the browser's multi-batch breakdown and each room result identical.
// A draw may span several independent, bounded model requests.
export const MAX_DRAW = 100;
export const MODEL_BATCH = 12;

function distribution(labels, field) {
  const counts = new Map();
  for (const row of labels) {
    const label = row[field];
    counts.set(label, (counts.get(label) ?? 0) + 1);
  }
  return Array.from(counts, ([label, count]) => ({
    label,
    count,
    percent: Number(((count * 100) / labels.length).toFixed(1)),
  })).toSorted((a, b) => b.count - a.count);
}

export function distributions(labels) {
  return {
    quality: distribution(labels, 'quality'),
    category: distribution(labels, 'category'),
    language: distribution(labels, 'language'),
  };
}
