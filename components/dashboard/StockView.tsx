"use client";

import { useEffect, useState } from "react";
import type { FeatureKey, ModelKey, StockArtifact } from "@/lib/types";
import { Card, Kpi, MODEL_COLORS, MODEL_KEYS, MODEL_LABELS, MODEL_SHORT, fmtDate, fmtInt, fmtPct, money } from "./ui";
import PriceHistoryChart from "./PriceHistoryChart";
import TestChart from "./TestChart";
import PredictionTable from "./PredictionTable";
import CallsTable from "./CallsTable";
import { FeatureComparisonTable, MetricsTable } from "./MetricsTables";

export interface Selection {
  feature: FeatureKey;
  model: ModelKey | "all";
}

const FEATURE_LABEL: Record<FeatureKey, string> = {
  price: "Price only",
  "price+transcript": "Price + transcript tone",
};

/** Loads one stock's results and lays out every section. Remounted (via key) when the stock changes. */
export default function StockView({ symbol, selection }: { symbol: string; selection: Selection }) {
  const [data, setData] = useState<StockArtifact | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    fetch(`/api/predict?symbol=${encodeURIComponent(symbol)}`)
      .then(async (r) => {
        const body = await r.json();
        if (!r.ok) throw new Error(body.error ?? "Failed to load results.");
        return body as StockArtifact;
      })
      .then((d) => {
        if (!cancelled) setData(d);
      })
      .catch((e: Error) => {
        if (!cancelled) setError(e.message);
      });
    return () => {
      cancelled = true;
    };
  }, [symbol]);

  if (error) return <Card><p className="text-sm" style={{ color: "#b91c1c" }}>{error}</p></Card>;
  if (!data) {
    return (
      <div className="grid gap-4 md:grid-cols-4">
        {[0, 1, 2, 3].map((i) => (
          <div key={i} className="h-24 animate-pulse rounded-2xl" style={{ background: "var(--surface)", border: "1px solid var(--border)" }} />
        ))}
      </div>
    );
  }

  const result = data.features[selection.feature];
  const metrics = result.metrics;
  const bestModel = MODEL_KEYS.reduce((a, b) => (metrics[b].r2 > metrics[a].r2 ? b : a));
  const lastClose = data.history.close[data.history.close.length - 1];
  const latestCall = data.calls[data.calls.length - 1];
  const testDays = data.split.testRecords;
  const modelLabel = selection.model === "all" ? "all three models" : MODEL_LABELS[selection.model];

  return (
    <div className="space-y-5">
      {/* Summary */}
      <section className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <Kpi
          label="Best test R²"
          value={`${metrics[bestModel].r2.toFixed(3)}`}
          hint={`${MODEL_LABELS[bestModel]} · ${FEATURE_LABEL[selection.feature]}`}
          accent={MODEL_COLORS[bestModel]}
        />
        <Kpi
          label="Testing period"
          value={`${fmtInt(testDays)} days`}
          hint={`${fmtDate(data.split.testStart)} → ${fmtDate(data.split.testEnd)}`}
        />
        <Kpi
          label="Latest close"
          value={money(lastClose)}
          hint={`${fmtPct(data.stats.totalChangePct, 1)} over ${data.dataPeriod.years} years`}
          accent="var(--ink-2)"
        />
        <Kpi
          label="Earnings calls"
          value={`${data.calls.length}`}
          hint={latestCall ? `Latest reported ${fmtDate(latestCall.callDate)}` : "No calls"}
          accent="#f59e0b"
        />
      </section>

      <Card
        title="Ten-year price history"
        subtitle={`${fmtDate(data.dataPeriod.start)} → ${fmtDate(data.dataPeriod.end)} · ${fmtInt(data.records)} trading days. Shaded area = testing period.`}
      >
        <PriceHistoryChart data={data} />
      </Card>

      <Card
        title="Testing period: actual vs predicted"
        subtitle={`${modelLabel} · ${FEATURE_LABEL[selection.feature]}. Each day is predicted from the 60 real trading days before it.`}
      >
        <TestChart result={result} model={selection.model} />
      </Card>

      <div className="grid gap-5 xl:grid-cols-5">
        <Card className="xl:col-span-3" title="Model performance" subtitle={`Test period only · ${FEATURE_LABEL[selection.feature]}`}>
          <MetricsTable data={data} feature={selection.feature} />
          <p className="mt-3 text-xs" style={{ color: "var(--muted)" }}>
            Bold green = best value in the column. R² closer to 1 is better; RMSE, MAE and MAPE closer to 0 are better.
          </p>
        </Card>

        <Card className="xl:col-span-2" title="Does the transcript tone help?" subtitle="Same model, price-only vs price + tone">
          <div className="space-y-2">
            {MODEL_KEYS.map((m) => {
              const p = data.features.price.metrics[m].r2;
              const t = data.features["price+transcript"].metrics[m].r2;
              return (
                <div key={m} className="flex items-center justify-between rounded-lg px-3 py-2" style={{ background: "var(--wash)" }}>
                  <span className="flex items-center gap-2 text-sm font-medium" style={{ color: "var(--ink)" }}>
                    <span className="h-2.5 w-2.5 rounded-full" style={{ background: MODEL_COLORS[m] }} />
                    {MODEL_SHORT[m]}
                  </span>
                  <span className="text-xs tabular-nums" style={{ color: "var(--muted)" }}>
                    {p.toFixed(3)} → {t.toFixed(3)}
                  </span>
                  <span className="text-sm font-semibold tabular-nums" style={{ color: t >= p ? "#047857" : "#b91c1c" }}>
                    {t - p >= 0 ? "+" : ""}{(t - p).toFixed(3)}
                  </span>
                </div>
              );
            })}
          </div>
          <div className="mt-4">
            <FeatureComparisonTable data={data} />
          </div>
        </Card>
      </div>

      <Card
        title="Predicted vs actual, every testing day"
        subtitle="Error = (predicted − actual) ÷ actual. Red = more than 5% off."
      >
        <PredictionTable result={result} />
      </Card>

      <Card
        title={`Earnings calls (${data.calls.length})`}
        subtitle="Report dates are the real dates from Alpha Vantage. The tone applies from the next trading day."
      >
        <CallsTable calls={data.calls} />
      </Card>
    </div>
  );
}
