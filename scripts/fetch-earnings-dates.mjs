/**
 * Fetches the REAL earnings report dates from Alpha Vantage (function=EARNINGS)
 * and caches them in data/earnings/<SYMBOL>.json as
 *   [{ fiscalDateEnding, reportedDate, reportTime }]
 *
 * One request per stock. These dates are the call dates used everywhere in the project.
 * Needs ALPHAVANTAGE_API_KEY in .env.local (never printed or committed).
 *
 * Usage: node scripts/fetch-earnings-dates.mjs
 */
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import path from "node:path";

const ROOT = path.dirname(path.dirname(fileURLToPath(import.meta.url)));
const OUT_DIR = path.join(ROOT, "data", "earnings");
const STOCKS = ["AAPL", "MSFT", "NVDA", "TSLA"];

function loadKey() {
  if (process.env.ALPHAVANTAGE_API_KEY) return process.env.ALPHAVANTAGE_API_KEY.trim();
  const envPath = path.join(ROOT, ".env.local");
  if (!existsSync(envPath)) return null;
  const line = readFileSync(envPath, "utf8").split("\n").find((l) => /^\s*ALPHAVANTAGE_API_KEY\s*=/.test(l));
  if (!line) return null;
  return line.split("=").slice(1).join("=").trim().replace(/^["']|["']$/g, "") || null;
}

const key = loadKey();
if (!key) {
  console.error("ALPHAVANTAGE_API_KEY is not set in .env.local.");
  process.exit(1);
}

mkdirSync(OUT_DIR, { recursive: true });
let failed = 0;
for (const symbol of STOCKS) {
  const url = `https://www.alphavantage.co/query?function=EARNINGS&symbol=${symbol}&apikey=${encodeURIComponent(key)}`;
  const res = await fetch(url, { signal: AbortSignal.timeout(30_000) });
  const json = await res.json();
  const note = json.Information || json.Note || json["Error Message"];
  if (note || !Array.isArray(json.quarterlyEarnings)) {
    failed += 1;
    console.log(`${symbol}: not saved — ${String(note ?? "unexpected response").slice(0, 160)}`);
    continue;
  }
  const rows = json.quarterlyEarnings
    .filter((r) => r.fiscalDateEnding && r.reportedDate)
    .map((r) => ({ fiscalDateEnding: r.fiscalDateEnding, reportedDate: r.reportedDate, reportTime: r.reportTime ?? "" }));
  writeFileSync(path.join(OUT_DIR, `${symbol}.json`), JSON.stringify(rows, null, 2));
  console.log(`${symbol}: ${rows.length} reported dates saved`);
  await new Promise((r) => setTimeout(r, 13_000)); // free tier: ~5 requests/minute
}
process.exitCode = failed ? 3 : 0;
