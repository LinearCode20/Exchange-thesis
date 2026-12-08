/**
 * Fiscal quarters and their real earnings report dates.
 *
 * Alpha Vantage labels transcripts by FISCAL quarter: NVDA "2024Q1" is the quarter ending
 * April 2023. The fiscal quarter end is computed from the company's fiscal year-end month,
 * and it is matched to the `fiscalDateEnding` of the Alpha Vantage EARNINGS data
 * (data/earnings/<SYMBOL>.json), which also gives the real `reportedDate`.
 */
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = path.dirname(path.dirname(path.dirname(fileURLToPath(import.meta.url))));

/** Month (1–12) in which each company's fiscal year ends. */
export const FISCAL_YEAR_END_MONTH = {
  AAPL: 9, // late September
  MSFT: 6, // June
  NVDA: 1, // late January
  TSLA: 12, // December (calendar year)
};

/**
 * Last day of a fiscal quarter, as a UTC Date.
 * @param {string} symbol  e.g. "NVDA"
 * @param {number} fy      fiscal year label used by Alpha Vantage (e.g. 2024)
 * @param {number} q       fiscal quarter 1–4
 */
export function fiscalQuarterEnd(symbol, fy, q) {
  const fyEnd = FISCAL_YEAR_END_MONTH[symbol];
  if (!fyEnd) throw new Error(`No fiscal year-end month configured for ${symbol}`);
  // Quarters end three months apart; Q4 ends in the fiscal year-end month.
  let month = fyEnd - 3 * (4 - q);
  let year = fy;
  if (month < 1) {
    month += 12;
    year -= 1;
  }
  // Date.UTC(year, month, 0) is the last day of `month` (month is 1-based here).
  return new Date(Date.UTC(year, month, 0));
}

/** The fixed study period (data/period.json). start inclusive, end exclusive. */
export function studyPeriod() {
  const raw = JSON.parse(fs.readFileSync(path.join(ROOT, "data", "period.json"), "utf8"));
  return { start: Date.parse(raw.start), end: Date.parse(raw.end), startIso: raw.start, endIso: raw.end };
}

/** Real EARNINGS rows for one stock: [{ fiscalDateEnding, reportedDate, reportTime }]. */
export function earningsRows(symbol) {
  const file = path.join(ROOT, "data", "earnings", `${symbol}.json`);
  if (!fs.existsSync(file)) {
    throw new Error(`${file} is missing. Run: node scripts/fetch-earnings-dates.mjs`);
  }
  return JSON.parse(fs.readFileSync(file, "utf8"));
}

/**
 * Fiscal quarters whose REAL report date falls inside the study period, oldest first.
 * A quarter without an EARNINGS row (not reported yet) is not listed.
 * @returns {{ year: number, quarter: number, quarterEnd: string, reportedDate: string, reportTime: string }[]}
 */
export function quarterList(symbol) {
  const { start, end } = studyPeriod();
  const byEnd = new Map(earningsRows(symbol).map((r) => [r.fiscalDateEnding, r]));
  const out = [];
  for (let fy = 2014; fy <= 2030; fy++) {
    for (let q = 1; q <= 4; q++) {
      const quarterEnd = fiscalQuarterEnd(symbol, fy, q);
      const iso = quarterEnd.toISOString().slice(0, 10);
      const row = byEnd.get(iso);
      if (!row) continue;
      const reported = Date.parse(row.reportedDate);
      if (reported < start || reported >= end) continue;
      out.push({ year: fy, quarter: q, quarterEnd: iso, reportedDate: row.reportedDate, reportTime: row.reportTime ?? "" });
    }
  }
  return out.sort((a, b) => a.reportedDate.localeCompare(b.reportedDate));
}
