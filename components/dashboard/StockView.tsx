"use client";

import { useEffect, useState } from "react";
import type { FeatureKey, ModelKey, StockArtifact } from "@/lib/types";
import { Section, Tile, MODEL_COLORS, MODEL_KEYS, MODEL_SHORT } from "./ui";
import PriceHistoryChart from "./PriceHistoryChart";
import LossChart from "./LossChart";
import TestChart from "./TestChart";
import PredictionTable from "./PredictionTable";
import CallsTable from "./CallsTable";
import { FeatureComparisonTable, MetricsTable } from "./MetricsTables";

export interface Selection {
  feature: FeatureKey;
  model: ModelKey | "all";
}

type Loaded = { symbol: string; data?: StockArtifact; error?: string };

/** True when a results file has every field the current dashboard reads (older files do not). */
function isCurrentResult(d: StockArtifact): boolean {
  return (
    Array.isArray(d.seeds) &&
    Array.isArray(d.calls) &&
    Boolean(d.transcriptCoverage?.warnings) &&
    Object.values(d.features ?? {}).every((f) => Boolean(f.metricsStd) && Boolean(f.loss) && Boolean(f.perSeed))
  );
}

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
  if (!isCurrentResult(loaded.data!)) {
    return (
      <Section>
        <p className="text-sm" style={{ color: "var(--ink-2)" }}>
          The results for <b>{symbol}</b> are from an earlier training run and are being updated. Run
          <code className="mx-1">npm run train</code> to regenerate them.
        </p>
      </Section>
    );
  }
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

/** "70 / 10 / 20": share of the trading days in each segment. */
function splitLabel(data: StockArtifact) {
  const total = data.records;
  const pct = (n: number) => Math.round((n / total) * 100);
  const { trainRecords, validationRecords, testRecords } = data.split;
  return `${pct(trainRecords)} / ${pct(validationRecords)} / ${pct(testRecords)}`;
}

function Results({ data, selection }: { data: StockArtifact; selection: Selection }) {
  const result = data.features[selection.feature];
  const featureLabel = selection.feature === "price" ? "Historical price only" : "Historical price + transcript tone";
  const modelLabel = selection.model === "all" ? "All models" : MODEL_SHORT[selection.model];

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap gap-3">
        <Tile value={`${data.dataPeriod.years} Years`} caption="Historical data" />
        <Tile value={splitLabel(data)} caption="Train / validation / test (chronological)" />
      </div>

      {selection.feature === "price+transcript" && data.transcriptCoverage.warnings.length > 0 && (
        <section
          role="alert"
          className="rounded-xl p-4 text-sm"
          style={{ background: "#fffbeb", border: "1px solid #fcd34d", color: "#92400e" }}
        >
          <b>Transcript data is incomplete for {data.symbol}.</b>
          <ul className="mt-1 list-disc pl-5">
            {data.transcriptCoverage.warnings.map((w) => (
              <li key={w}>{w}</li>
            ))}
          </ul>
          <p className="mt-1">Quarters without a usable call get a neutral tone (0). Treat the transcript results with caution.</p>
        </section>
      )}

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

      <Section title="Training and Validation Loss">
        <p className="mb-3 text-sm" style={{ color: "var(--muted)" }}>
          MSE after each epoch (seed {data.seeds[0]}). Dashed = training, solid = validation. Dotted line = epoch whose weights were kept.
          A validation curve that rises while training keeps falling means overfitting.
        </p>
        <LossChart result={result} model={selection.model} />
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
