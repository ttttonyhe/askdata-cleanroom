import type { TextStreamPart, ToolSet } from "ai";

// Words with measured excess frequency in LLM text (Kobak et al. 2024; Liang et al. 2024; Geng and Trotta,
// ACL Findings 2025), plus the usual filler.
export const BANNED_WORDS = [
  "delve", "intricate", "showcase", "underscore", "pivotal", "crucial", "meticulous", "comprehensive", "notably",
  "robust", "seamless", "leverage", "landscape", "realm", "tapestry", "testament", "multifaceted", "navigate",
  "foster", "garner", "elevate", "unlock", "vibrant", "nuanced", "insightful",
];

export const STYLE_RULES = `Write like a careful analyst talking to a buyer who is not an engineer.
- Use plain words for what was measured. Do not mention SQL, column names, tool names or refusal codes unless the buyer asks how something was measured.
- Call measurement tools without commentary. Write the answer only after the measurements are in; never announce what you are about to check.
- Plain prose in short paragraphs, with no Markdown: no headings, no asterisks for bold or italics, no tables, and no bullet lists unless the buyer asks for a list.
- Start with the answer. No preamble such as "Here's what I found" or "Great question", and no closing offer such as "Let me know if you need more".
- Do not restate the question and do not stack hedges. Say what was measured and what is unknown.
- Use straight quotes, commas and periods. Never use em dashes or en dashes; write ranges as "10 to 20".
- Write large numbers with comma separators, such as 100,000, and percentages without a space, such as 83%. Write "about", never an approximation sign.
- Write an interval as "likely between 4,100 and 7,000", never as "CI" or "confidence interval".
- Never use these words or their forms: ${BANNED_WORDS.join(", ")}.`;

// gpt-oss writes curly quotes, non-breaking hyphens, narrow or non-breaking spaces and its own citation brackets
// such as 【#1】, which the page would show as text; each has a plain form.
const PLAIN: Record<string, string> = {
  "\u2018": "'",
  "\u2019": "'",
  "\u201C": '"',
  "\u201D": '"',
  "\u2026": "...",
  "\u2010": "-",
  "\u2011": "-",
  "\u3010": "[",
  "\u3011": "]",
};
const SPACE = /[\u00A0\u2007\u2009\u202F]/;
const CONTROL = /\p{Cc}/u;
const EMOJI = /[\u{1F000}-\u{1FAFF}\u{2600}-\u{27BF}]|\u{FE0F}|\u{200D}/u;
const EM_DASH = "\u2014";
const EN_DASH = "\u2013";

/**
 * Character-level rewriter that survives arbitrary chunk boundaries: dashes become commas, quotes, hyphens and spaces
 * take their plain forms, and Markdown bold markers (**) disappear, since answers render as plain text.
 */
export function createNormalizer() {
  let pendingSpace = "";
  let afterDash = false;
  let pendingStar = false;
  let last = "";

  const rewrite = (raw: string): string => {
    const char = SPACE.test(raw) ? " " : raw;
    // An en dash between digits is a range and becomes a hyphen; any other dash becomes a comma.
    if (char === EN_DASH && !pendingSpace && /\d/.test(last)) return "-";
    if (char === EM_DASH || char === EN_DASH) {
      const repeated = afterDash;
      pendingSpace = "";
      afterDash = true;
      return repeated ? "" : ",";
    }
    if (afterDash && char === " ") return "";
    if (EMOJI.test(char) || (CONTROL.test(char) && char !== "\n" && char !== "\t")) return "";
    if (afterDash) {
      afterDash = false;
      return ` ${PLAIN[char] ?? char}`;
    }
    if (char === " ") {
      pendingSpace += char;
      return "";
    }
    // A percentage keeps no space before its sign, as the style rules ask.
    if (char === "%" && /\d/.test(last)) pendingSpace = "";
    const out = (pendingSpace ? " " : "") + (PLAIN[char] ?? char);
    pendingSpace = "";
    return out;
  };

  const emit = (char: string): string => {
    const out = rewrite(char);
    if (out) last = out.at(-1) ?? last;
    return out;
  };

  // A single "*" waits for the next character: "**" is dropped, anything else is let through.
  const push = (char: string): string => {
    if (char === "*") {
      pendingStar = !pendingStar;
      return "";
    }
    const held = pendingStar ? emit("*") : "";
    pendingStar = false;
    return held + emit(char);
  };

  return {
    write: (text: string) => Array.from(text, push).join(""),
    end: () => {
      const rest = (pendingStar ? emit("*") : "") + (afterDash ? "" : pendingSpace);
      pendingSpace = "";
      afterDash = false;
      pendingStar = false;
      return rest;
    },
  };
}

/** The normalizer over a finished text, for answers that arrive whole as tool input, where a model may escape a quote twice. */
export function plainText(text: string): string {
  const normalizer = createNormalizer();
  return (normalizer.write(text.replaceAll('\\"', '"')) + normalizer.end()).trim();
}

/**
 * Holds each step's text until the step shows what it is. Text written just before a lookup is the model narrating
 * its plan ("I am checking...") and is dropped; text before an answer component or at the end of a step is the
 * answer and is sent. Once a component is placed, the rest of the answer streams without holding.
 */
export function dropPlanning<TOOLS extends ToolSet>(isComponent: (toolName: string) => boolean) {
  let held: TextStreamPart<TOOLS>[] = [];
  const dropped = new Set<string>();
  let live = false;

  return new TransformStream<TextStreamPart<TOOLS>, TextStreamPart<TOOLS>>({
    transform(part, controller) {
      const release = () => {
        held.forEach((item) => controller.enqueue(item));
        held = [];
      };
      switch (part.type) {
        case "text-start":
        case "text-delta":
        case "text-end":
          if (dropped.has(part.id)) return;
          if (live) controller.enqueue(part);
          else held.push(part);
          return;
        case "tool-input-start":
          if (isComponent(part.toolName)) {
            live = true;
            release();
          } else {
            held.forEach((item) => "id" in item && dropped.add(item.id));
            held = [];
          }
          controller.enqueue(part);
          return;
        case "finish-step":
          release();
          controller.enqueue(part);
          return;
        default:
          controller.enqueue(part);
      }
    },
    flush(controller) {
      held.forEach((item) => controller.enqueue(item));
    },
  });
}

/** streamText transform applying the normalizer to every text part. */
export function normalizeStream<TOOLS extends ToolSet>() {
  const normalizers = new Map<string, ReturnType<typeof createNormalizer>>();
  return new TransformStream<TextStreamPart<TOOLS>, TextStreamPart<TOOLS>>({
    transform(part, controller) {
      if (part.type === "text-delta") {
        let normalizer = normalizers.get(part.id);
        if (!normalizer) {
          normalizer = createNormalizer();
          normalizers.set(part.id, normalizer);
        }
        const text = normalizer.write(part.text);
        if (text) controller.enqueue({ ...part, text });
        return;
      }
      if (part.type === "text-end") {
        const rest = normalizers.get(part.id)?.end().trimEnd();
        if (rest) controller.enqueue({ type: "text-delta", id: part.id, text: rest } as TextStreamPart<TOOLS>);
        normalizers.delete(part.id);
      }
      controller.enqueue(part);
    },
  });
}

// The prompt allows no brackets but citations such as [#3], the form the page links; gpt-oss also writes 【#3】 and
// 【3】, and both leave as [#3]. Models sometimes write a component's name or arguments in place of the call, as in
// "[ seq=1 label_column="topic" ]"; neither reaches the buyer.
// An open bracket holds the text back until it closes; one that runs on this long is prose after all, whether or not
// it closes, so the outcome does not depend on how the text was chunked.
const LONGEST_MARKER = 300;
// A bare number counts only in gpt-oss's own brackets, so a closed interval such as [0, 50] is never taken for one.
const CITATION = /^(?:\[#\d+(?:\s*,\s*#?\d+)*\]|\u3010#?\d+(?:\s*,\s*#?\d+)*\u3011)$/;
const GPT_CITATION = /\u3010#?(\d+(?:\s*,\s*#?\d+)*)\u3011/g;
// A group holds no other open bracket, so "[0, 50) words [#1]" keeps its interval and its citation.
const BRACKET = new RegExp(`[[\\u3010][^[\\]\\u3010\\u3011\\n]{0,${LONGEST_MARKER - 2}}[\\]\\u3011]`, "g");
const OPEN_BRACKET = /[[\u3010][^\]\u3011\n]*$/;
const COMPONENT_NAME = /\bshow_[a-z_]+\b/gi;

// A removed group leaves one mark per character until the component names are gone, so the words on either side stay
// apart and every length check sees the same offsets as the raw stream did.
const GAP = "\0";

/** Removes every bracket group but citations, innermost first, so nested arguments go with their group. */
function unbracket(text: string): string {
  const next = text.replace(BRACKET, (group) => (CITATION.test(group) ? group : GAP.repeat(group.length)));
  return next === text ? text : unbracket(next);
}

/** Rewrites gpt-oss's citations into the page's form, which numbers every seq: 【3, 4】 becomes [#3, #4]. */
function plainCitations(text: string): string {
  return text.replace(GPT_CITATION, (_, list: string) => `[${list.split(/\s*,\s*/).map((seq) => `#${seq.replace("#", "")}`).join(", ")}]`);
}

/** Splits text into what can go out now and what must wait: an open bracket, or the unfinished last word. */
function settle(text: string, final: boolean): { ready: string; held: string } {
  // Citations take the page's form before the cut, which can fall on the space inside one.
  const kept = plainCitations(unbracket(text));
  // Only a bracket opened within the last LONGEST_MARKER characters may still be a marker; an older one is prose.
  const start = Math.max(0, kept.length - (LONGEST_MARKER - 1));
  const offset = kept.slice(start).search(OPEN_BRACKET);
  const open = offset >= 0 ? start + offset : -1;
  const waiting = !final && open >= 0;
  const body = waiting ? kept.slice(0, open) : kept;
  const cut = final || waiting ? body.length : Math.max(body.lastIndexOf(" "), body.lastIndexOf("\n")) + 1;
  const ready = body.slice(0, cut).replace(COMPONENT_NAME, "").replaceAll(GAP, "");
  return { ready, held: body.slice(cut) + (waiting ? kept.slice(open) : "") };
}

/** Removes stray component markers from text, holding back an open bracket or the unfinished last word of each delta. */
export function stripMarkers<TOOLS extends ToolSet>() {
  const pending = new Map<string, string>();
  return new TransformStream<TextStreamPart<TOOLS>, TextStreamPart<TOOLS>>({
    transform(part, controller) {
      if (part.type === "text-delta") {
        const { ready, held } = settle((pending.get(part.id) ?? "") + part.text, false);
        pending.set(part.id, held);
        if (ready) controller.enqueue({ ...part, text: ready });
        return;
      }
      if (part.type === "text-end") {
        const { ready } = settle(pending.get(part.id) ?? "", true);
        if (ready) controller.enqueue({ type: "text-delta", id: part.id, text: ready } as TextStreamPart<TOOLS>);
        pending.delete(part.id);
      }
      controller.enqueue(part);
    },
  });
}
