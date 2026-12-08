/**
 * Downloads earnings-call transcripts from Alpha Vantage (function=EARNINGS_CALL_TRANSCRIPT).
 *
 * Which quarters: the fiscal quarters whose REAL report date is inside the study period
 * (data/period.json, see scripts/lib/fiscal.mjs). The report dates come from data/earnings/.
 *
 * Each quarter ends in one of three states:
 *   - valid:       data/transcripts/<SYMBOL>/<YYYY>Q<n>.json exists AND contains transcript text.
 *                  A file that exists but has no text or holds an API note is NOT valid and is fetched again.
 *   - unavailable: the API answered without transcript text. Recorded in
 *                  data/transcripts/unavailable.json with the reason and the attempt dates.
 *                  Retried automatically after RETRY_DAYS, so a transcript published later is picked up.
 *   - missing:     not fetched yet (or the last request failed); fetched on the next run.
 *
 * Resumable: a daily quota stop keeps everything already saved.
 *
 * Needs ALPHAVANTAGE_API_KEY in .env.local (never printed or committed).
 *
 * Usage:
 *   node scripts/fetch-transcripts.mjs                 # all stocks
 *   node scripts/fetch-transcripts.mjs --stock AAPL    # one stock
 *
 * Exit codes: 0 done, 2 endpoint is premium for this key, 3 daily quota hit.
 */
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import path from "node:path";
import { quarterList } from "./lib/fiscal.mjs";

const ROOT = path.dirname(path.dirname(fileURLToPath(import.meta.url)));
const OUT_ROOT = path.join(ROOT, "data", "transcripts");
const UNAVAILABLE_FILE = path.join(OUT_ROOT, "unavailable.json");
const STOCKS = ["AAPL", "MSFT", "NVDA", "TSLA"];
const SLEEP_MS = 13_000; // Alpha Vantage free tier: ~5 requests/minute
const RETRY_DAYS = 30; // an unavailable quarter is asked again after this many days

// ------------------------------------------------------------------ env --

/** Reads ALPHAVANTAGE_API_KEY from .env.local without echoing it. */
function loadKey() {
  if (process.env.ALPHAVANTAGE_API_KEY) return process.env.ALPHAVANTAGE_API_KEY.trim();
  const envPath = path.join(ROOT, ".env.local");
  if (!existsSync(envPath)) return null;
  const line = readFileSync(envPath, "utf8")
    .split("\n")
    .find((l) => /^\s*ALPHAVANTAGE_API_KEY\s*=/.test(l));
  if (!line) return null;
  const value = line.split("=").slice(1).join("=").trim().replace(/^["']|["']$/g, "");
  return value || null;
}

// ------------------------------------------------------------ validity --

/** Spoken text of a transcript response (the `transcript` list of turns, each with `content`). */
function transcriptText(raw) {
  const turns = raw?.transcript;
  if (!Array.isArray(turns)) return "";
  return turns.map((t) => (typeof t?.content === "string" ? t.content : "")).filter(Boolean).join("\n");
}

/** True when a saved file holds real transcript text and no API note. */
function isValidFile(file) {
  try {
    const cached = JSON.parse(readFileSync(file, "utf8"));
    if (classifyNote(cached.raw) !== null) return false;
    return transcriptText(cached.raw).trim().length > 0;
  } catch {
    return false; // unreadable or half-written file: fetch again
  }
}

function loadUnavailable() {
  return existsSync(UNAVAILABLE_FILE) ? JSON.parse(readFileSync(UNAVAILABLE_FILE, "utf8")) : {};
}

function saveUnavailable(map) {
  writeFileSync(UNAVAILABLE_FILE, JSON.stringify(map, null, 2));
}

// ------------------------------------------------------------------ api --

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

/**
 * Alpha Vantage reports limits and premium gating as a JSON note instead of an
 * HTTP error, so inspect the body.
 * @returns {null | "premium" | "quota" | "other"}
 */
function classifyNote(json) {
  const msg = `${json?.Information ?? ""} ${json?.Note ?? ""} ${json?.["Error Message"] ?? ""}`.toLowerCase();
  if (!msg.trim()) return null;
  // The quota message also contains "premium plans" (as an upgrade link), so check it first.
  if (msg.includes("rate limit") || msg.includes("per day") || msg.includes("call frequency")) return "quota";
  if (msg.includes("premium endpoint") || msg.includes("premium api")) return "premium";
  return "other";
}

async function fetchQuarter(key, symbol, year, quarter) {
  const url =
    `https://www.alphavantage.co/query?function=EARNINGS_CALL_TRANSCRIPT` +
    `&symbol=${encodeURIComponent(symbol)}&quarter=${year}Q${quarter}&apikey=${encodeURIComponent(key)}`;
  const res = await fetch(url, { signal: AbortSignal.timeout(30_000) });
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return res.json();
}

// ----------------------------------------------------------------- main --

async function main() {
  const key = loadKey();
  if (!key) {
    console.error("ALPHAVANTAGE_API_KEY is not set in .env.local — add it first (see .env.example).");
    process.exit(1);
  }

  const onlyArg = process.argv.indexOf("--stock");
  const only = onlyArg >= 0 ? process.argv[onlyArg + 1]?.toUpperCase() : null;
  const stocks = only ? STOCKS.filter((s) => s === only) : STOCKS;
  if (stocks.length === 0) {
    console.error(`Unknown stock "${only}". Options: ${STOCKS.join(", ")}`);
    process.exit(1);
  }

  const unavailable = loadUnavailable();
  const now = Date.now();
  const totals = { valid: 0, fetched: 0, unavailable: 0, skippedUnavailable: 0, failed: 0 };

  for (const symbol of stocks) {
    const dir = path.join(OUT_ROOT, symbol);
    mkdirSync(dir, { recursive: true });
    unavailable[symbol] ??= {};
    const quarters = quarterList(symbol);
    console.log(`\n=== ${symbol} (${quarters.length} fiscal quarters in the study period) ===`);

    for (const { year, quarter, reportedDate } of quarters) {
      const label = `${year}Q${quarter}`;
      const file = path.join(dir, `${label}.json`);

      if (isValidFile(file)) {
        totals.valid += 1;
        continue;
      }
      if (existsSync(file)) console.log(`  ${label}  saved file has no transcript text — fetching again`);

      const record = unavailable[symbol][label];
      if (record && now - Date.parse(record.lastAttempt) < RETRY_DAYS * 86_400_000) {
        totals.skippedUnavailable += 1;
        console.log(`  ${label}  unavailable (${record.reason}); next retry after ${new Date(Date.parse(record.lastAttempt) + RETRY_DAYS * 86_400_000).toISOString().slice(0, 10)}`);
        continue;
      }

      let json;
      try {
        json = await fetchQuarter(key, symbol, year, quarter);
      } catch (err) {
        totals.failed += 1; // network problem: nothing is recorded, the next run tries again
        console.log(`  ${label}  request failed: ${err.message}`);
        continue;
      }
      totals.fetched += 1;

      const note = classifyNote(json);
      if (note === "premium") {
        console.error(`\n  ${symbol} ${label}: this endpoint needs a premium Alpha Vantage plan for this key.`);
        saveUnavailable(unavailable);
        throw new StopRun(2);
      }
      if (note === "quota") {
        console.error(`\n  Daily quota reached after ${totals.fetched} request(s) this run.`);
        console.error("  Run `node scripts/fetch-transcripts.mjs` again after the quota resets.");
        saveUnavailable(unavailable);
        throw new StopRun(3);
      }

      const text = transcriptText(json);
      if (note === null && text.trim()) {
        writeFileSync(file, JSON.stringify({ symbol, year, quarter, reportedDate, fetchedAt: new Date().toISOString(), raw: json }, null, 2));
        delete unavailable[symbol][label];
        totals.valid += 1;
        console.log(`  ${label}  saved (${text.split(/\s+/).length} words)`);
      } else {
        const reason = note === "other" ? `API note: ${(json?.Information ?? json?.Note ?? json?.["Error Message"] ?? "").slice(0, 120)}` : "empty transcript";
        unavailable[symbol][label] = {
          reason,
          attempts: (record?.attempts ?? 0) + 1,
          firstAttempt: record?.firstAttempt ?? new Date().toISOString(),
          lastAttempt: new Date().toISOString(),
        };
        totals.unavailable += 1;
        console.log(`  ${label}  unavailable — ${reason}`);
      }
      saveUnavailable(unavailable);
      await sleep(SLEEP_MS);
    }
  }

  saveUnavailable(unavailable);
  console.log(
    `\nDone. valid ${totals.valid}, fetched now ${totals.fetched}, newly unavailable ${totals.unavailable}, ` +
      `skipped (recently unavailable) ${totals.skippedUnavailable}, failed ${totals.failed}.`,
  );
  console.log(`Unavailable quarters are listed in ${path.relative(ROOT, UNAVAILABLE_FILE)}.`);
}

/** Thrown to stop with a specific exit code without calling process.exit() (keeps open sockets from aborting Node on Windows). */
class StopRun extends Error {
  constructor(code) {
    super(`stop with exit code ${code}`);
    this.code = code;
  }
}

main().catch((err) => {
  if (err instanceof StopRun) {
    process.exitCode = err.code;
    return;
  }
  console.error("fetch-transcripts failed:", err);
  process.exitCode = 1;
});
