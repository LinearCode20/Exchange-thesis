/**
 * Tone of an earnings-call transcript, from the Loughran & McDonald (2011)
 * financial sentiment dictionary (data/dictionaries/lm-words.json).
 *
 * Raw tone      = (positive − negative) / (positive + negative), in [−1, +1]
 *                 (0 when the text has no positive or negative financial words).
 * Uncertainty   = uncertainty words / all words.
 *
 * The LM dictionary replaces the earlier hand-written keyword list. Words are
 * counted only when they appear in the dictionary; no other keywords are used.
 *
 * Pure and deterministic: same text → same numbers.
 */
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import path from "node:path";

const DICT_PATH = path.join(
  path.dirname(path.dirname(path.dirname(fileURLToPath(import.meta.url)))),
  "data",
  "dictionaries",
  "lm-words.json",
);
const dict = JSON.parse(readFileSync(DICT_PATH, "utf8"));
const POSITIVE = new Set(dict.positive);
const NEGATIVE = new Set(dict.negative);
const UNCERTAIN = new Set(dict.uncertainty);

/** Lowercase alphabetic tokens. Apostrophes are kept as word breaks ("company's" → "company", "s"). */
function tokenize(text) {
  return text.toLowerCase().match(/[a-z]+/g) ?? [];
}

/**
 * @param {string} text  full transcript text
 * @returns {{ toneRaw: number, uncertainty: number, positive: number, negative: number, words: number }}
 */
export function scoreTranscript(text) {
  const tokens = tokenize(text ?? "");
  let positive = 0;
  let negative = 0;
  let uncertain = 0;
  for (const w of tokens) {
    if (POSITIVE.has(w)) positive += 1;
    if (NEGATIVE.has(w)) negative += 1;
    if (UNCERTAIN.has(w)) uncertain += 1;
  }
  const toneRaw = positive + negative === 0 ? 0 : (positive - negative) / (positive + negative);
  const uncertainty = tokens.length === 0 ? 0 : uncertain / tokens.length;
  return {
    toneRaw: Math.round(toneRaw * 1000) / 1000,
    uncertainty: Math.round(uncertainty * 100000) / 100000,
    positive,
    negative,
    words: tokens.length,
  };
}
