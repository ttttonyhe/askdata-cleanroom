// The catalog of datasets, and which of them a few words find.
import { turn } from "../helpers.ts";
import type { Column } from "./rows.ts";

type Forms = [title: string, supplier: string, description: string];

/** What the site says about one dataset. */
export class Listing {
  readonly id: string;
  readonly title: string;
  readonly supplier: string;
  readonly description: string;
  #forms: Forms | null = null;

  constructor(item: { id: string; title: string; supplier: string; description: string }) {
    this.id = item.id;
    this.title = item.title;
    this.supplier = item.supplier;
    this.description = item.description;
  }

  /** The title, supplier and description as word forms between spaces, made when somebody first searches. */
  get forms(): Forms {
    const formsOf = (text: string) => ` ${wordsOf(text).map(formOf).join(" ")} `;
    return (this.#forms ??= [formsOf(this.title), formsOf(this.supplier), formsOf(this.description)]);
  }
}

/** What one request may see: its session's listings, and the rows their sellers have approved by now. */
export type Catalog = { listings: readonly Listing[]; rows: ReadonlyMap<string, Column> };

/** A listing as the page and the agent get it. */
export type Hit = { id: string; title: string; supplier: string; description: string; hasRows: boolean };
export const hitOf = (listing: Listing, rows: Catalog["rows"]): Hit => ({ ...listing, hasRows: rows.has(listing.id) });

const STOPWORDS = new Set("a an and are as at be by data dataset datasets for from in into is of on or the to with".split(" "));

/** The listings that have any word of the query, best match first. A word that few listings have counts for more. */
export async function find(listings: readonly Listing[], query: string): Promise<Listing[]> {
  const words = [...new Set(wordsOf(query))].filter((word) => word.length > 1 && !STOPWORDS.has(word)).slice(0, 12);
  if (!words.length) return [...listings];

  const matchers = words.map(matcher);
  const found: { listing: Listing; fits: number[] }[] = [];
  for (const listing of listings) {
    await turn();
    const [title, supplier, description] = listing.forms;
    const fits = matchers.map((fit) => Math.max(3 * fit(title), 2 * fit(supplier), fit(description)));
    if (fits.some(Boolean)) found.push({ listing, fits });
  }

  const weights = words.map((_, i) => Math.log(1 + listings.length / Math.max(1, found.filter(({ fits }) => fits[i]).length)));
  const scoreOf = (fits: number[]) => fits.reduce((score, fit, i) => score + fit * (weights[i] as number), 0);
  return found
    .map(({ listing, fits }) => ({ listing, score: scoreOf(fits) }))
    .sort((a, b) => b.score - a.score || a.listing.title.localeCompare(b.listing.title))
    .map(({ listing }) => listing);
}

// Scripts that write words apart. In the others a word can start anywhere.
const APART = String.raw`\p{Script=Latin}\p{Script=Greek}\p{Script=Cyrillic}\p{N}`;
const WORD = new RegExp(`[${APART}][${APART}+#]*|(?:(?![${APART}])[\\p{L}\\p{M}])+`, "gu");
const WRITTEN_APART = new RegExp(`^[${APART}]`, "u");

/** The words of a text, with case, width and accents aside. */
function wordsOf(text: string): string[] {
  const plain = text.normalize("NFKD").replace(/[\u0300-\u036F]/gu, "").normalize("NFKC").toLowerCase();
  return plain.match(WORD) ?? [];
}

/**
 * One form for a noun's singular and plural: "city" and "cities" are "citi". Short words keep their "s", or "AIS" would
 * be "AI". A full stemmer goes too far for a catalog, where "marketing" is not "market".
 */
function formOf(word: string): string {
  const singular = word.length > 3 ? word.replace(/(?<=ss|sh|ch|x)es$|(?<!^new|[us])s$/u, "") : word;
  return singular.replace(/(?:ie|y)$/u, "i");
}

/**
 * Says how well a text's forms fit a word: 1 with the word itself and half with a longer one that begins with it, so
 * "health" finds "healthcare". Up to three letters begin too many words for that, as "cat" does "catalog".
 */
function matcher(word: string): (forms: string) => number {
  if (!WRITTEN_APART.test(word)) return (forms) => (forms.includes(word) ? 1 : 0);
  const form = formOf(word);
  return (forms) => {
    // Few texts have the word, and looking for a space first takes longer.
    if (!forms.includes(form)) return 0;
    if (forms.includes(` ${form} `)) return 1;
    return form.length > 3 && forms.includes(` ${form}`) ? 0.5 : 0;
  };
}
