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
- Never use these words or their forms: ${BANNED_WORDS.join(", ")}.`;

const QUOTES: Record<string, string> = { "\u2018": "'", "\u2019": "'", "\u201C": '"', "\u201D": '"', "\u2026": "..." };
const EMOJI = /[\u{1F000}-\u{1FAFF}\u{2600}-\u{27BF}]|\u{FE0F}|\u{200D}/u;
const EM_DASH = "\u2014";
const EN_DASH = "\u2013";

/**
 * Character-level rewriter that survives arbitrary chunk boundaries: dashes become commas, quotes go straight,
 * and Markdown bold markers (**) disappear, since answers render as plain text.
 */
export function createNormalizer() {
  let pendingSpace = "";
  let afterDash = false;
  let pendingStar = false;
  let last = "";

  const rewrite = (char: string): string => {
    // An en dash between digits is a range and becomes a hyphen; any other dash becomes a comma.
    if (char === EN_DASH && !pendingSpace && /\d/.test(last)) return "-";
    if (char === EM_DASH || char === EN_DASH) {
      pendingSpace = "";
      afterDash = true;
      return ",";
    }
    if (afterDash && char === " ") return "";
    if (EMOJI.test(char)) return "";
    if (afterDash) {
      afterDash = false;
      return ` ${QUOTES[char] ?? char}`;
    }
    if (char === " ") {
      pendingSpace += char;
      return "";
    }
    const out = (pendingSpace ? " " : "") + (QUOTES[char] ?? char);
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

// Component names and bare bracketed numbers never belong in prose, but models sometimes write them in place of a
// tool call. Citations keep their [#seq] form, which this leaves alone.
const MARKER = /\bshow_[a-z_]+\b(?:\[[^\]]*\])?|\[\d+\]|\[(?:component|placeholder)[^\]]*\]/gi;

/** Removes stray component markers from text, holding back only the unfinished last word of each delta. */
export function stripMarkers<TOOLS extends ToolSet>() {
  const pending = new Map<string, string>();
  return new TransformStream<TextStreamPart<TOOLS>, TextStreamPart<TOOLS>>({
    transform(part, controller) {
      if (part.type === "text-delta") {
        const text = (pending.get(part.id) ?? "") + part.text;
        const cut = Math.max(text.lastIndexOf(" "), text.lastIndexOf("\n")) + 1;
        pending.set(part.id, text.slice(cut));
        const ready = text.slice(0, cut).replace(MARKER, "");
        if (ready) controller.enqueue({ ...part, text: ready });
        return;
      }
      if (part.type === "text-end") {
        const rest = (pending.get(part.id) ?? "").replace(MARKER, "");
        if (rest) controller.enqueue({ type: "text-delta", id: part.id, text: rest } as TextStreamPart<TOOLS>);
        pending.delete(part.id);
      }
      controller.enqueue(part);
    },
  });
}
