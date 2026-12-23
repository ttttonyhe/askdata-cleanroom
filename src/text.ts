// The prose of an answer: the rules its writer gets, and the rewriting it goes through on its way out.
import type { TextStreamPart, ToolSet } from "ai";

// Words that models overuse (Kobak et al. 2024; Liang et al. 2024; Geng and Trotta, ACL Findings 2025), plus filler.
const BANNED_WORDS =
  "delve, intricate, showcase, underscore, pivotal, crucial, meticulous, comprehensive, notably, robust, seamless, " +
  "leverage, landscape, realm, tapestry, testament, multifaceted, navigate, foster, garner, elevate, unlock, vibrant, " +
  "nuanced, insightful";

export const STYLE_RULES = `Write like a careful analyst talking to a buyer who is not an engineer.
- Use plain words for what was measured. Do not mention SQL, column names, tool names or refusal codes unless the buyer asks how something was measured.
- Call measurement tools without commentary. Write the answer only after the measurements are in; never announce what you are about to check.
- Plain prose in short paragraphs, with no Markdown: no headings, no asterisks for bold or italics, no tables, and no bullet lists unless the buyer asks for a list.
- Start with the answer. No preamble such as "Here's what I found" or "Great question", and no closing offer such as "Let me know if you need more".
- Do not restate the question and do not stack hedges. Say what was measured and what is unknown.
- Use straight quotes, commas and periods. Never use em dashes or en dashes; write ranges as "10 to 20".
- Write large numbers with comma separators, such as 100,000, and percentages without a space, such as 83%. Write "about", never an approximation sign.
- Write an interval as "likely between 4,100 and 7,000", never as "CI" or "confidence interval".
- Never use these words or their forms: ${BANNED_WORDS}.`;

const EMOJI = String.raw`\u{FE0F}\u{2600}-\u{27BF}\u{1F000}-\u{1FAFF}\u{200D}`;
// The page shows an answer as plain text, so what models write for looks takes its plain form, in this order.
const REWRITES: [RegExp, string][] = [
  [new RegExp(String.raw`[${EMOJI}]|(?![\n\t])\p{Cc}`, "gu"), ""],
  [/\*\*/g, ""],
  [/[ \u00A0\u2007\u2009\u202F]+/g, " "],
  // An en dash right after a digit is a range. Every other dash becomes a comma.
  [/(?<=\d)\u2013/g, "-"],
  [/(?: ?[\u2013\u2014])+ ?/g, ", "],
  [/(?<=\d) %/g, "%"],
  [/[\u2018\u2019]/g, "'"],
  [/[\u201C\u201D]/g, '"'],
  [/[\u2010\u2011]/g, "-"],
  [/\u2026/g, "..."],
  [/\u3010/g, "["],
  [/\u3011/g, "]"],
];
// The characters above whose plain form depends on what comes next to them.
const GAP = String.raw`[${EMOJI}\s\p{Cc}\u2013\u2014*%]`;

const rewrite = (text: string): string => REWRITES.reduce((result, [pattern, plain]) => result.replace(pattern, plain), text);

/** Rewrites a finished text. One that arrives as a tool's input can have its quotes escaped twice. */
export const plainText = (text: string): string => rewrite(text.replaceAll('\\"', '"')).trim();

// Models sometimes write a component's name or arguments in place of the call, as in [ seq=1 label_column="topic" ].
// Neither reaches the buyer. Past this length an open bracket is prose.
const LONGEST_GROUP = 300;
const OPEN = String.raw`[\[\u3010]`;
const CLOSE = String.raw`[\]\u3011]`;
const GROUP = new RegExp(String.raw`${OPEN}[^\[\]\u3010\u3011\n]{0,${LONGEST_GROUP - 2}}${CLOSE}`, "gu");
// A name at the very end may still grow.
const COMPONENT_NAME = /\bshow_[a-z_]+\b(?!$)/gi;
// The page links [#3]. gpt-oss also writes 【#3】 and 【3】. A bare number counts in its brackets only, because [0, 50] is an interval.
const CITATION = /^(?:\[#|\u3010#?)\d+(?:\s*,\s*#?\d+)*[\]\u3011]$/;

/** Removes component names and bracket groups, innermost first, so that nested arguments go with theirs. Citations stay. */
function dropMarkers(text: string): string {
  const next = text.replace(COMPONENT_NAME, "").replace(GROUP, (group) => {
    // A control character keeps the words around the group apart until the rewriting removes it.
    if (!CITATION.test(group)) return "\0";
    return `[${(group.match(/\d+/g) ?? []).map((seq) => `#${seq}`).join(", ")}]`;
  });
  return next === text ? text : dropMarkers(next);
}

// What the next piece can still change: the last two words with the gap between them, and a bracket that is still open.
// A gap is tried only from its start, or a long run of spaces would hold the thread for seconds.
const LAST_WORDS = String.raw`(?<!\w)(?:(?:\w+|(?<!${GAP}))${GAP}+)?\w*`;
const OPEN_GROUP = String.raw`(?:${OPEN}[^\]\u3011\n]{0,${LONGEST_GROUP - 2}})?`;
const UNSETTLED = new RegExp(`${LAST_WORDS}${OPEN_GROUP}$`, "u");

/** Rewrites a text that arrives in pieces. */
class Rewriter {
  #pending = "";

  write(text: string): string {
    const all = dropMarkers(this.#pending + text);
    const settled = all.search(UNSETTLED);
    this.#pending = all.slice(settled);
    return rewrite(all.slice(0, settled));
  }

  end(): string {
    // The space finishes the last word, and trimming takes it back.
    const rest = rewrite(dropMarkers(`${this.#pending} `)).trimEnd();
    this.#pending = "";
    return rest;
  }
}

/** Rewrites every text of a streamed answer. */
export function rewriteTexts<TOOLS extends ToolSet>() {
  const rewriters = new Map<string, Rewriter>();
  return new TransformStream<TextStreamPart<TOOLS>, TextStreamPart<TOOLS>>({
    transform(part, controller) {
      if (part.type === "text-start") rewriters.set(part.id, new Rewriter());
      if (part.type === "text-delta" || part.type === "text-end") {
        const rewriter = rewriters.get(part.id);
        const text = part.type === "text-end" ? rewriter?.end() : rewriter?.write(part.text);
        if (text) controller.enqueue({ type: "text-delta", id: part.id, text });
      }
      if (part.type !== "text-delta") controller.enqueue(part);
    },
  });
}

/**
 * Holds each step's text until the step shows what it is. Text before a lookup is the model telling its plan and is
 * dropped. Text before a component or at the end of a step is the answer, which streams freely once a component stands.
 */
export function dropPlanning<TOOLS extends ToolSet>(isComponent: (toolName: string) => boolean) {
  const dropped = new Set<string>();
  let held: { id: string; part: TextStreamPart<TOOLS> }[] = [];
  let answering = false;

  return new TransformStream<TextStreamPart<TOOLS>, TextStreamPart<TOOLS>>({
    transform(part, controller) {
      const release = () => {
        for (const text of held) controller.enqueue(text.part);
        held = [];
      };
      switch (part.type) {
        case "text-start":
        case "text-delta":
        case "text-end":
          if (dropped.has(part.id)) return;
          if (!answering) {
            held.push({ id: part.id, part });
            return;
          }
          break;

        case "tool-input-start":
          if (isComponent(part.toolName)) {
            answering = true;
            release();
          } else {
            for (const { id } of held) dropped.add(id);
            held = [];
          }
          break;

        case "finish-step":
          release();
      }
      controller.enqueue(part);
    },
  });
}
