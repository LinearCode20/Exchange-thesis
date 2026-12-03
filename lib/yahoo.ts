/**
 * Minimal Yahoo Finance client for the live API routes:
 *   fetchChart  → /api/quote (live price)
 *   fetchSearch → /api/earnings (news and video headlines)
 * Neither endpoint needs a cookie/crumb. Training data is fetched by ml/data.py.
 */

const UA =
  "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36";

const BASE = "https://query1.finance.yahoo.com";
const TIMEOUT_MS = 10_000;

/**
 * GET with a hard timeout - on flaky networks a connect can hang for
 * minutes otherwise; this fails fast so the page can show an error.
 * One retry, since a dropped or timed-out attempt usually succeeds on retry.
 */
async function safeFetch(
  url: string,
  headers: Record<string, string> = {},
): Promise<Response> {
  try {
    return await fetch(url, {
      headers: { "User-Agent": UA, ...headers },
      cache: "no-store",
      signal: AbortSignal.timeout(TIMEOUT_MS),
    });
  } catch {
    return fetch(url, {
      headers: { "User-Agent": UA, ...headers },
      cache: "no-store",
      signal: AbortSignal.timeout(TIMEOUT_MS),
    });
  }
}

export interface YahooChartResult {
  meta: Record<string, unknown> & {
    symbol: string;
    currency: string;
    exchangeName: string;
    fullExchangeName?: string;
    regularMarketPrice: number;
    chartPreviousClose: number;
    regularMarketDayHigh?: number;
    regularMarketDayLow?: number;
    fiftyTwoWeekHigh?: number;
    fiftyTwoWeekLow?: number;
    regularMarketVolume?: number;
    regularMarketTime?: number;
    longName?: string;
    shortName?: string;
  };
  timestamp: number[];
  quote: {
    open: (number | null)[];
    high: (number | null)[];
    low: (number | null)[];
    close: (number | null)[];
    volume: (number | null)[];
  };
}

export async function fetchChart(
  symbol: string,
  range = "6mo",
  interval = "1d",
): Promise<YahooChartResult> {
  const res = await safeFetch(
    `${BASE}/v8/finance/chart/${encodeURIComponent(symbol)}?range=${range}&interval=${interval}`,
  );
  if (!res.ok) {
    throw new Error(`Yahoo chart request failed (${res.status})`);
  }
  const json = await res.json();
  const result = json?.chart?.result?.[0];
  if (!result) {
    throw new Error(`No data found for symbol "${symbol}"`);
  }
  return {
    meta: result.meta,
    timestamp: result.timestamp ?? [],
    quote: result.indicators?.quote?.[0] ?? { open: [], high: [], low: [], close: [], volume: [] },
  };
}

export interface YahooSearchResult {
  quotes: {
    symbol: string;
    shortname?: string;
    longname?: string;
  }[];
  news: {
    title: string;
    publisher: string;
    link: string;
  }[];
}

export async function fetchSearch(symbol: string): Promise<YahooSearchResult> {
  const res = await safeFetch(
    `${BASE}/v1/finance/search?q=${encodeURIComponent(symbol)}&newsCount=8&videosCount=0&quotesCount=2`,
  );
  if (!res.ok) return { quotes: [], news: [] };
  const json = await res.json();
  return {
    quotes: json?.quotes ?? [],
    news: (json?.news ?? []).map(
      (n: { title?: string; publisher?: string; link?: string }) => ({
        title: n.title ?? "",
        publisher: n.publisher ?? "",
        link: n.link ?? "",
      }),
    ),
  };
}
