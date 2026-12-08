/**
 * Turns cached transcripts into one tone value per earnings call.
 *
 *   data/transcripts/<SYMBOL>/<YYYY>Q<n>.json  (raw, written by fetch-transcripts.mjs)
 *   data/earnings/<SYMBOL>.json                (real report dates, fetch-earnings-dates.mjs)
 *        ↓
 *   data/transcripts/<SYMBOL>.tone.json
 *
 * Steps per call:
 *   1. raw tone from the Loughran–McDonald dictionary (scripts/lib/tone.mjs)
 *   2. call date = the REAL reported date. Calls without a reported date are skipped (no estimate).
 *   3. relative tone: z-score of the raw tone against the company's OWN PREVIOUS calls only
 *      (expanding window, at least MIN_HISTORY earlier calls). This removes the constant
 *      positive bias of management speech, so a call counts as upbeat only if it is more upbeat
 *      than that company's usual calls. Clipped at ±3σ and scaled to [−1, +1].
 *
 * Usage: node scripts/build-tone.mjs
 */
import { existsSync, mkdirSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import path from "node:path";
import { scoreTranscript } from "./lib/tone.mjs";
import { fiscalQuarterEnd, quarterList } from "./lib/fiscal.mjs";

const ROOT = path.dirname(path.dirname(fileURLToPath(import.meta.url)));
const TRANSCRIPT_ROOT = path.join(ROOT, "data", "transcripts");
const EARNINGS_ROOT = path.join(ROOT, "data", "earnings");
const STOCKS = ["AAPL", "MSFT", "NVDA", "TSLA"];
const MIN_HISTORY = 4; // earlier calls needed before a z-score is meaningful
const Z_CLIP = 3;

/** Spoken text from an Alpha Vantage response (`transcript` = list of turns with `content`). */
function extractText(node) {
  if (node == null) return "";
  if (typeof node === "string") return node;
  if (Array.isArray(node)) return node.map(extractText).filter(Boolean).join("\n");
  if (typeof node === "object") {
    const direct = node.content ?? node.text;
    if (typeof direct === "string") return direct;
    if (node.transcript != null) return extractText(node.transcript);
  }
  return "";
}

function loadReportDates(symbol) {
  const file = path.join(EARNINGS_ROOT, `${symbol}.json`);
  if (!existsSync(file)) return new Map();
  return new Map(JSON.parse(readFileSync(file, "utf8")).map((r) => [r.fiscalDateEnding, r]));
}

/** Scored calls for one stock, oldest first, with the relative (z-score) tone filled in. */
function buildSymbol(symbol) {
  const dir = path.join(TRANSCRIPT_ROOT, symbol);
  const inPeriod = new Set(quarterList(symbol).map((q) => `${q.year}Q${q.quarter}`));
  const reportDates = loadReportDates(symbol);
  const calls = [];
  let noText = 0;
  let noDate = 0;
  if (!existsSync(dir)) return { calls, noText, noDate };

  for (const file of readdirSync(dir).filter((f) => f.endsWith(".json")).sort()) {
    const cached = JSON.parse(readFileSync(path.join(dir, file), "utf8"));
    if (!inPeriod.has(`${cached.year}Q${cached.quarter}`)) continue; // outside the fixed study period
    const text = extractText(cached.raw?.transcript ?? cached.raw);
    if (!text.trim()) {
      noText += 1;
      continue;
    }
    const fiscalEnd = fiscalQuarterEnd(symbol, cached.year, cached.quarter).toISOString().slice(0, 10);
    const report = reportDates.get(fiscalEnd);
    if (!report) {
      noDate += 1;
      continue;
    }
    const score = scoreTranscript(text);
    calls.push({
      year: cached.year,
      quarter: cached.quarter,
      fiscalDateEnding: fiscalEnd,
      callDate: report.reportedDate,
      dateSource: "alphavantage-EARNINGS",
      reportTime: report.reportTime,
      positive: score.positive,
      negative: score.negative,
      words: score.words,
      uncertainty: score.uncertainty,
      toneRaw: score.toneRaw,
    });
  }
  calls.sort((a, b) => a.callDate.localeCompare(b.callDate));

  // Relative tone: each z-score uses only the company's EARLIER calls.
  calls.forEach((call, i) => {
    const history = calls.slice(0, i).map((c) => c.toneRaw);
    if (history.length < MIN_HISTORY) {
      call.toneZ = null;
      call.tone = 0;
      return;
    }
    const mean = history.reduce((a, b) => a + b, 0) / history.length;
    const variance = history.reduce((a, b) => a + (b - mean) ** 2, 0) / (history.length - 1);
    const sd = Math.sqrt(variance);
    const z = sd === 0 ? 0 : (call.toneRaw - mean) / sd;
    call.toneZ = Math.round(z * 1000) / 1000;
    call.tone = Math.round((Math.max(-Z_CLIP, Math.min(Z_CLIP, z)) / Z_CLIP) * 1000) / 1000;
  });
  return { calls, noText, noDate };
}

function main() {
  mkdirSync(TRANSCRIPT_ROOT, { recursive: true });
  for (const symbol of STOCKS) {
    const { calls, noText, noDate } = buildSymbol(symbol);
    const out = path.join(TRANSCRIPT_ROOT, `${symbol}.tone.json`);
    // Raw transcripts are git-ignored, so a fresh clone has none. Never replace a
    // committed tone file with an empty one: that would silently zero the tone feature.
    if (calls.length === 0 && existsSync(out)) {
      console.log(`${symbol}: no cached transcripts, keeping existing ${path.relative(ROOT, out)}`);
      continue;
    }

    // Which expected fiscal quarters have no usable call? Listed explicitly, never filled with zeros.
    const have = new Set(calls.map((c) => `${c.year}Q${c.quarter}`));
    const expected = quarterList(symbol).map((q) => `${q.year}Q${q.quarter}`);
    const missing = expected.filter((q) => !have.has(q));
    const warnings = [];
    if (missing.length) warnings.push(`${missing.length} of ${expected.length} fiscal quarters have no usable call: ${missing.join(", ")}`);
    if (noText) warnings.push(`${noText} transcript(s) had no text`);
    if (noDate) warnings.push(`${noDate} transcript(s) had no matching report date (not used)`);

    writeFileSync(out, JSON.stringify({
      symbol,
      generatedAt: new Date().toISOString(),
      method: {
        dictionary: "Loughran & McDonald (2011) master dictionary",
        raw: "(positive - negative) / (positive + negative)",
        relative: `z-score vs earlier calls of the same company (min ${MIN_HISTORY}), clipped at ±${Z_CLIP}σ, scaled to [-1, 1]`,
      },
      coverage: { expected: expected.length, available: calls.length, missing, warnings },
      calls,
    }, null, 2));

    const scored = calls.filter((c) => c.toneZ !== null).length;
    console.log(
      `${symbol}: ${calls.length}/${expected.length} calls with a reported date (${scored} with relative tone) → ${path.relative(ROOT, out)}`,
    );
    for (const w of warnings) console.log(`  WARNING ${symbol}: ${w}`);
  }
}

main();
