/**
 * Verifies that every earnings-call transcript is matched with the correct report date.
 *
 * For each cached transcript (data/transcripts/<SYMBOL>/<YYYY>Q<n>.json):
 *   1. the fiscal quarter end is computed from the company's fiscal year-end month
 *      (scripts/lib/fiscal.mjs) and must equal an Alpha Vantage fiscalDateEnding (data/earnings);
 *   2. the report date must come 0–90 days after that quarter end;
 *   3. the transcript text should mention the fiscal year it claims (e.g. "fiscal 2024");
 *   4. the report date used by the tone (data/transcripts/<SYMBOL>.tone.json) must equal the
 *      EARNINGS report date.
 *
 * Writes data/verification/transcripts.json and prints every problem. Exit code 1 if any check fails.
 * Usage: node scripts/verify-transcripts.mjs
 */
import { existsSync, mkdirSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import path from "node:path";
import { fiscalQuarterEnd } from "./lib/fiscal.mjs";

const ROOT = path.dirname(path.dirname(fileURLToPath(import.meta.url)));
const STOCKS = ["AAPL", "MSFT", "NVDA", "TSLA"];
const MAX_LAG_DAYS = 90;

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

/** True if the text names the fiscal year: "fiscal 2024", "fiscal year 2024", "FY2024", "FY 2024", "2024 fiscal". */
function mentionsFiscalYear(text, fy) {
  const re = new RegExp(`(fiscal(\\s+year)?\\s+${fy}\\b|\\bFY\\s?${fy}\\b|\\b${fy}\\s+fiscal\\b)`, "i");
  return re.test(text);
}

/** Weaker: the year number appears anywhere (calendar-year companies such as TSLA say "Q1 2024"). */
function mentionsYear(text, year) {
  const yy = String(year).slice(-2);
  // Two-digit forms some companies use, e.g. "fiscal '18" or "fiscal ’18".
  return new RegExp(`\\b${year}\\b|['‘’]\\s?${yy}\\b`).test(text);
}

const days =(a, b) => Math.round((Date.parse(b) - Date.parse(a)) / 86_400_000);
const problems = [];
const report = { generatedAt: new Date().toISOString(), stocks: {} };

for (const symbol of STOCKS) {
  const dir = path.join(ROOT, "data", "transcripts", symbol);
  const earningsFile = path.join(ROOT, "data", "earnings", `${symbol}.json`);
  const toneFile = path.join(ROOT, "data", "transcripts", `${symbol}.tone.json`);
  const earnings = existsSync(earningsFile) ? JSON.parse(readFileSync(earningsFile, "utf8")) : [];
  const byEnd = new Map(earnings.map((r) => [r.fiscalDateEnding, r]));
  const tone = existsSync(toneFile) ? JSON.parse(readFileSync(toneFile, "utf8")).calls : [];
  const toneByEnd = new Map(tone.map((c) => [c.fiscalDateEnding, c]));

  const rows = [];
  if (existsSync(dir)) {
    for (const file of readdirSync(dir).filter((f) => f.endsWith(".json")).sort()) {
      const cached = JSON.parse(readFileSync(path.join(dir, file), "utf8"));
      const label = `${symbol} ${cached.year}Q${cached.quarter}`;
      const quarterEnd = fiscalQuarterEnd(symbol, cached.year, cached.quarter).toISOString().slice(0, 10);
      const report = byEnd.get(quarterEnd);
      const text = extractText(cached.raw?.transcript ?? cached.raw);
      const row = {
        quarter: `${cached.year}Q${cached.quarter}`,
        fiscalQuarterEnd: quarterEnd,
        matchedEarningsRow: Boolean(report),
        reportedDate: report?.reportedDate ?? null,
        lagDays: report ? days(quarterEnd, report.reportedDate) : null,
        reportTime: report?.reportTime ?? "",
        mentionsFiscalYear: mentionsFiscalYear(text, cached.year),
        mentionsYear: mentionsYear(text, cached.year),
        toneUsesSameDate: toneByEnd.has(quarterEnd) ? toneByEnd.get(quarterEnd).callDate === report?.reportedDate : null, // null = outside the study period
        problems: [],
      };
      if (!report) row.problems.push("no EARNINGS row for this fiscal quarter end");
      else {
        if (row.lagDays < 0 || row.lagDays > MAX_LAG_DAYS) row.problems.push(`report lag ${row.lagDays} days is outside 0–${MAX_LAG_DAYS}`);
        if (row.toneUsesSameDate === false) row.problems.push("tone file uses a different call date");
      }
      if (!text.trim()) row.problems.push("transcript text is empty");
      else if (!row.mentionsYear) row.problems.push(`text does not mention ${cached.year} at all`);
      for (const p of row.problems) problems.push(`${label}: ${p}`);
      rows.push(row);
    }
  }

  const matched = rows.filter((r) => r.matchedEarningsRow);
  const lags = matched.map((r) => r.lagDays).sort((a, b) => a - b);
  report.stocks[symbol] = {
    transcripts: rows.length,
    matchedToReportDate: matched.length,
    mentionsFiscalYear: rows.filter((r) => r.mentionsFiscalYear).length,
    mentionsYear: rows.filter((r) => r.mentionsYear).length,
    lagDays: lags.length ? { min: lags[0], median: lags[Math.floor(lags.length / 2)], max: lags.at(-1) } : null,
    rows,
  };
  console.log(
    `${symbol}: ${rows.length} transcripts, ${matched.length} matched to a report date, ` +
      `${report.stocks[symbol].mentionsFiscalYear} name the fiscal year, ${report.stocks[symbol].mentionsYear} mention the year` +
      (lags.length ? `, lag ${lags[0]}–${lags.at(-1)} days (median ${lags[Math.floor(lags.length / 2)]})` : ""),
  );
}

const outDir = path.join(ROOT, "data", "verification");
mkdirSync(outDir, { recursive: true });
writeFileSync(path.join(outDir, "transcripts.json"), JSON.stringify({ ...report, problems }, null, 2));

if (problems.length) {
  console.log(`\n${problems.length} problem(s):`);
  for (const p of problems) console.log(`  - ${p}`);
} else {
  console.log("\nAll checks passed.");
}
console.log(`Written to ${path.join(outDir, "transcripts.json")}`);
process.exitCode = problems.length ? 1 : 0;
