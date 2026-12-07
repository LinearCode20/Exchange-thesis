"use client";

import { useEffect, useState } from "react";
import type { FeatureKey, ModelKey, StockArtifact } from "@/lib/types";
import { Section, Tile, MODEL_COLORS, MODEL_KEYS, MODEL_SHORT } from "./ui";
import PriceHistoryChart from "./PriceHistoryChart";
import TestChart from "./TestChart";
import PredictionTable from "./PredictionTable";
import CallsTable from "./CallsTable";
import { FeatureComparisonTable, MetricsTable } from "./MetricsTables";

export interface Selection {
  feature: FeatureKey;
  model: ModelKey | "all";
}

type Loaded = { symbol: string; data?: StockArtifact; error?: string };

/**
 * Shows one stock's results. When another stock is picked, the previous results stay on screen
 * (dimmed) until the new ones arrive, so the page never goes blank and the layout never jumps.
 */
export default function StockView({ symbol, selection }: { symbol: string; selection: Selection }) {
  const [loaded, setLoaded] = useState<Loaded | null>(null);

  useEffect(() => {
    let cancelled = false;
    fetch(`/api/predict?symbol=${encodeURIComponent(symbol)}`)
      .then(async (r) => {
        const body = await r.json();
        if (!r.ok) throw new Error(body.error ?? "Failed to load results.");
        return body as StockArtifact;
      })
      .then((data) => {
        if (!cancelled) setLoaded({ symbol, data });
      })
      .catch((e: Error) => {
        if (!cancelled) setLoaded({ symbol, error: e.message });
      });
    return () => {
      cancelled = true;
    };
  }, [symbol]);

  // Nothing loaded yet (first visit only).
  if (!loaded) return <Section><p className="text-sm" style={{ color: "var(--muted)" }}>Loading {symbol}…</p></Section>;
  if (loaded.error) return <Section><p className="text-sm" style={{ color: "#dc2626" }}>{loaded.error}</p></Section>;

  const stale = loaded.symbol !== symbol;
  return (
    <div
      aria-busy={stale}
      className="transition-opacity duration-200"
      style={{ opacity: stale ? 0.55 : 1, pointerEvents: stale ? "none" : "auto" }}
    >
      <Results data={loaded.data!} selection={selection} />
    </div>
  );
}

function Results({ data, selection }: { data: StockArtifact; selection: Selection }) {
  const result = data.features[selection.feature];
  const featureLabel = selection.feature === "price" ? "Historical price only" : "Historical price + transcript tone";
  const modelLabel = selection.model === "all" ? "All models" : MODEL_SHORT[selection.model];

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap gap-3">
        <Tile value={`${data.dataPeriod.years} Years`} caption="Historical data" />
        <Tile value={`${data.config.splitPct} / ${100 - data.config.splitPct}`} caption="Chronological split" />
      </div>

      <Section title="Historical Stock Prices and Test-Period Predictions">
        <p className="mb-3 text-sm" style={{ color: "var(--muted)" }}>
          {data.symbol} · {featureLabel} · {modelLabel}. Black = actual close. Dashed = predicted close on the testing period.
        </p>
        <PriceHistoryChart data={data} result={result} model={selection.model} />
        <div className="mt-2 flex flex-wrap gap-4 text-sm">
          <span>Actual <b style={{ color: "var(--ink)" }}>━</b></span>
          {MODEL_KEYS.filter((m) => selection.model === "all" || selection.model === m).map((m) => (
            <span key={m} style={{ color: MODEL_COLORS[m] }}>{MODEL_SHORT[m]} predicted ┅</span>
          ))}
        </div>
      </Section>

      <Section title="Actual vs Predicted — Test Period">
        <TestChart result={result} model={selection.model} />
      </Section>

      <Section title="Model Performance">
        <MetricsTable data={data} feature={selection.feature} />
      </Section>

      <Section title="Feature Set Comparison — Ablation Study">
        <p className="mb-3 text-sm" style={{ color: "var(--muted)" }}>
          Same models, same split. Only the input differs: price only vs price + earnings-call tone.
        </p>
        <FeatureComparisonTable data={data} />
      </Section>

      <Section title="Test-Period Prediction Table">
        <PredictionTable result={result} />
      </Section>

      <Section title={`Earnings Calls Used for the Tone (${data.calls.length})`}>
        <p className="mb-3 text-sm" style={{ color: "var(--muted)" }}>
          Report dates are the real dates from Alpha Vantage. Raw tone = Loughran–McDonald positive vs negative words.
          Relative tone compares each call with the company&apos;s earlier calls. The tone applies from the next trading day.
        </p>
        <CallsTable calls={data.calls} />
      </Section>
    </div>
  );
}
