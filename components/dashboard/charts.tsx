"use client";

import { useMemo, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ComposedChart,
  LabelList,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { ModelKey, ModelMetrics, StockArtifact } from "@/lib/types";
import {
  BASELINE_COLOR,
  BASELINE_LABEL,
  BASELINE_SUB,
  Card,
  CardTitle,
  LineSwatch,
  MODEL_COLORS,
  MODEL_LABELS,
  money,
} from "./ui";

/** All three models, in display order. Charts take the subset to draw. */
export const ALL_MODELS: ModelKey[] = ["srnn", "gru", "lstm"];

interface ChartRow {
  t: string;
  hist: number | null;
  srnn: number | null;
  gru: number | null;
  lstm: number | null;
}

interface TooltipEntry {
  dataKey?: string | number;
  value?: number | string;
}

const THEME = {
  grid: "#eceef2",
  axis: "#d7dbe2",
  tick: "#8a919c",
  ink: "#374151",
  surface: "#ffffff",
};

const fmtTick = (t: string) =>
  new Date(`${t}T00:00:00`).toLocaleDateString("en-US", { month: "short", day: "numeric" });

const fmtYear = (t: string) => t.slice(0, 4);

function TooltipBox({
  active,
  label,
  payload,
  labelFmt = fmtTick,
}: {
  active?: boolean;
  label?: string;
  payload?: TooltipEntry[];
  labelFmt?: (t: string) => string;
}) {
  if (!active || !payload?.length) return null;
  return (
    <div
      className="rounded-lg px-3 py-2 text-xs shadow-sm"
      style={{ background: THEME.surface, border: "1px solid var(--border)", color: THEME.ink }}
    >
      <div className="font-medium" style={{ color: "var(--ink)" }}>
        {labelFmt(String(label))}
      </div>
      {payload.map((p) => (
        <div key={p.dataKey} className="mt-1 flex items-center gap-1.5">
          <span
            aria-hidden
            className="h-2 w-2 rounded-full"
            style={{ background: MODEL_COLORS[p.dataKey as keyof typeof MODEL_COLORS] ?? "#111" }}
          />
          {p.dataKey === "hist" ? "Close" : MODEL_LABELS[p.dataKey as "srnn" | "gru" | "lstm"]}{" "}
          {money(Number(p.value))}
        </div>
      ))}
    </div>
  );
}

function Legend({ showHistorical, models }: { showHistorical: boolean; models: ModelKey[] }) {
  return (
    <div
      className="flex flex-wrap items-center justify-center gap-x-6 gap-y-1 text-sm"
      style={{ color: "var(--ink-2)" }}
    >
      {showHistorical && (
        <span className="flex items-center gap-2">
          <LineSwatch color={MODEL_COLORS.hist} /> Historical
        </span>
      )}
      {models.map((m) => (
        <span key={m} className="flex items-center gap-2">
          <LineSwatch color={MODEL_COLORS[m]} dashed /> {MODEL_LABELS[m]}
        </span>
      ))}
    </div>
  );
}

/** Main chart: full history (solid black) + 60-day prediction (dashed). */
export function HistoryPredictionChart({
  data,
  days,
  models = ALL_MODELS,
}: {
  data: StockArtifact;
  days: number; // history window to display (Infinity = all)
  models?: ModelKey[]; // forecast lines to draw
}) {
  const rows = useMemo<ChartRow[]>(() => {
    const n = data.history.dates.length;
    const start = days === Infinity ? 0 : Math.max(0, n - days);
    const out: ChartRow[] = [];
    for (let i = start; i < n; i++) {
      out.push({
        t: data.history.dates[i],
        hist: data.history.close[i],
        srnn: null,
        gru: null,
        lstm: null,
      });
    }
    for (let k = 0; k < data.future.dates.length; k++) {
      out.push({
        t: data.future.dates[k],
        hist: null,
        srnn: data.future.srnn[k],
        gru: data.future.gru[k],
        lstm: data.future.lstm[k],
      });
    }
    return out;
  }, [data, days]);

  const lastHistDate = data.history.dates[data.history.dates.length - 1];
  const maxY = useMemo(() => {
    let m = 0;
    for (const r of rows) {
      for (const v of [r.hist, ...models.map((k) => r[k])]) if (v != null && v > m) m = v;
    }
    return m * 1.08;
  }, [rows, models]);

  const dashed = (key: ModelKey, color: string) => (
    <Line
      key={key}
      dataKey={key}
      stroke={color}
      strokeWidth={2}
      strokeDasharray="6 4"
      connectNulls={false}
      dot={false}
      activeDot={{ r: 4, strokeWidth: 0 }}
    />
  );

  return (
    <Card>
      <CardTitle>Stock Price: Historical Data + Next {data.config.horizon} Days Prediction</CardTitle>
      <div className="mt-3">
        <Legend showHistorical models={models} />
      </div>
      <div className="mt-3 h-80 w-full">
        <ResponsiveContainer width="100%" height="100%">
          <ComposedChart data={rows} margin={{ top: 12, right: 16, bottom: 4, left: 0 }}>
            <CartesianGrid stroke={THEME.grid} vertical={false} />
            <XAxis
              dataKey="t"
              tickFormatter={fmtYear}
              tick={{ fill: THEME.tick, fontSize: 12 }}
              tickLine={false}
              axisLine={{ stroke: THEME.axis }}
              minTickGap={72}
            />
            <YAxis
              domain={[0, maxY]}
              tick={{ fill: THEME.tick, fontSize: 12 }}
              tickLine={false}
              axisLine={false}
              width={56}
              tickFormatter={(v: number) => `$${Math.round(v)}`}
            />
            <Tooltip content={(props: unknown) => <TooltipBox {...(props as object)} />} />
            <Line
              dataKey="hist"
              stroke={MODEL_COLORS.hist}
              strokeWidth={1.6}
              connectNulls={false}
              dot={false}
              activeDot={{ r: 4, strokeWidth: 0 }}
            />
            {models.map((k) => dashed(k, MODEL_COLORS[k]))}
            <ReferenceLine
              x={lastHistDate}
              stroke="#9ca3af"
              strokeDasharray="6 4"
              label={{
                value: `Next ${data.config.horizon} Days`,
                position: "insideBottomRight",
                fill: THEME.ink,
                fontSize: 12,
              }}
            />
          </ComposedChart>
        </ResponsiveContainer>
      </div>
      <div className="mt-1 text-center text-xs" style={{ color: "var(--muted)" }}>
        Year
      </div>
    </Card>
  );
}

/** Right-hand chart: the three model forecasts across the horizon. */
export function FutureChart({
  data,
  height = "h-72",
  models = ALL_MODELS,
}: {
  data: StockArtifact;
  height?: string;
  models?: ModelKey[];
}) {
  const lastClose = data.history.close[data.history.close.length - 1];
  const rows = useMemo(() => {
    const out = [
      { day: 0, srnn: lastClose, gru: lastClose, lstm: lastClose },
    ];
    for (let k = 0; k < data.future.dates.length; k++) {
      out.push({
        day: k + 1,
        srnn: data.future.srnn[k],
        gru: data.future.gru[k],
        lstm: data.future.lstm[k],
      });
    }
    return out;
  }, [data, lastClose]);

  let min = Infinity;
  let max = -Infinity;
  for (const r of rows) {
    for (const k of models) {
      min = Math.min(min, r[k]);
      max = Math.max(max, r[k]);
    }
  }

  return (
    <Card className="flex flex-col">
      <CardTitle>Next {data.config.horizon} Days Prediction</CardTitle>
      <div className="mt-3 flex-1">
        <Legend showHistorical={false} models={models} />
        <div className={`mt-3 w-full ${height}`}>
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={rows} margin={{ top: 12, right: 16, bottom: 4, left: 0 }}>
              <CartesianGrid stroke={THEME.grid} vertical={false} />
              <XAxis
                dataKey="day"
                tick={{ fill: THEME.tick, fontSize: 12 }}
                tickLine={false}
                axisLine={{ stroke: THEME.axis }}
                domain={[0, data.config.horizon]}
                ticks={[0, 10, 20, 30, 40, 50, 60].filter((t) => t <= data.config.horizon)}
              />
              <YAxis
                domain={[min * 0.96, max * 1.04]}
                tick={{ fill: THEME.tick, fontSize: 12 }}
                tickLine={false}
                axisLine={false}
                width={56}
                tickFormatter={(v: number) => `$${Math.round(v)}`}
              />
              <Tooltip content={(props: unknown) => <TooltipBox {...(props as object)} labelFmt={(l) => `Day ${l}`} />} />
              {models.map((k) => (
                <Line key={k} dataKey={k} stroke={MODEL_COLORS[k]} strokeWidth={2} strokeDasharray="6 4" dot={false} />
              ))}
            </LineChart>
          </ResponsiveContainer>
        </div>
        <div className="mt-1 text-center text-xs" style={{ color: "var(--muted)" }}>
          Days
        </div>
      </div>
    </Card>
  );
}

/** Results tab: one-step-ahead test-set predictions vs actual. */
export function TestSetChart({ data, models = ALL_MODELS }: { data: StockArtifact; models?: ModelKey[] }) {
  const rows = useMemo<ChartRow[]>(
    () =>
      data.testSeries.dates.map((d, i) => ({
        t: d,
        hist: data.testSeries.actual[i],
        srnn: data.testSeries.srnn[i],
        gru: data.testSeries.gru[i],
        lstm: data.testSeries.lstm[i],
      })),
    [data],
  );

  return (
    <Card>
      <CardTitle>Test Set: Actual vs Predicted (one step ahead)</CardTitle>
      <p className="mt-0.5 text-xs" style={{ color: "var(--muted)" }}>
        {data.split.testStart} → {data.split.testEnd} · {data.split.testRecords} trading days
      </p>
      <div className="mt-3">
        <Legend showHistorical models={models} />
      </div>
      <div className="mt-3 h-80 w-full">
        <ResponsiveContainer width="100%" height="100%">
          <ComposedChart data={rows} margin={{ top: 12, right: 16, bottom: 4, left: 0 }}>
            <CartesianGrid stroke={THEME.grid} vertical={false} />
            <XAxis
              dataKey="t"
              tickFormatter={fmtTick}
              tick={{ fill: THEME.tick, fontSize: 12 }}
              tickLine={false}
              axisLine={{ stroke: THEME.axis }}
              minTickGap={72}
            />
            <YAxis
              domain={["auto", "auto"]}
              tick={{ fill: THEME.tick, fontSize: 12 }}
              tickLine={false}
              axisLine={false}
              width={56}
              tickFormatter={(v: number) => `$${v}`}
            />
            <Tooltip content={(props: unknown) => <TooltipBox {...(props as object)} />} />
            <Line dataKey="hist" stroke={MODEL_COLORS.hist} strokeWidth={1.6} dot={false} />
            {models.map((k) => (
              <Line key={k} dataKey={k} stroke={MODEL_COLORS[k]} strokeWidth={2} strokeDasharray="6 4" dot={false} />
            ))}
          </ComposedChart>
        </ResponsiveContainer>
      </div>
    </Card>
  );
}

/* --------------------- Model performance comparison --------------------- */

type MetricKey = keyof ModelMetrics;

const METRIC_OPTIONS: { key: MetricKey; label: string; better: "higher" | "lower"; digits: number }[] = [
  { key: "r2", label: "R²", better: "higher", digits: 3 },
  { key: "rmse", label: "RMSE", better: "lower", digits: 2 },
  { key: "mae", label: "MAE", better: "lower", digits: 2 },
  { key: "mape", label: "MAPE (%)", better: "lower", digits: 2 },
];

interface BarRow {
  key: ModelKey | "baseline" | "gap";
  name: string;
  value: number | null;
}

/** R² axis ticks every 0.25 from the (possibly negative) minimum up to 1. */
function r2Ticks(rows: BarRow[]): number[] {
  const min = Math.min(0, ...rows.map((r) => r.value ?? 0));
  const lo = min < 0 ? Math.floor((min - 0.15) * 4) / 4 : 0;
  const out: number[] = [];
  for (let t = lo; t <= 1 + 1e-9; t += 0.25) out.push(Math.round(t * 100) / 100);
  return out;
}

/**
 * Bar chart of one test-set metric for SRNN, GRU, LSTM and, separated by a gap
 * and a dashed divider, the persistence baseline (grey, hatched). All values
 * come from the same test segment.
 */
export function MetricsComparisonChart({ data }: { data: StockArtifact }) {
  const [metric, setMetric] = useState<MetricKey>("r2");
  const opt = METRIC_OPTIONS.find((o) => o.key === metric) ?? METRIC_OPTIONS[0];

  const rows: BarRow[] = [
    ...ALL_MODELS.map((k) => ({ key: k, name: MODEL_LABELS[k].split(" ")[0], value: data.metrics[k][metric] })),
    { key: "gap", name: "", value: null },
    { key: "baseline", name: "Baseline", value: data.persistence[metric] },
  ];
  const fmt = (v: number) => v.toFixed(opt.digits);

  return (
    <Card>
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <CardTitle>Model Performance Comparison Chart</CardTitle>
          <p className="mt-0.5 text-xs" style={{ color: "var(--muted)" }}>
            Test period {data.split.testStart} → {data.split.testEnd} ({data.split.testRecords} trading days), identical
            for every bar · {opt.better === "higher" ? "higher" : "lower"} is better
          </p>
        </div>
        <div className="flex gap-1" role="group" aria-label="Metric">
          {METRIC_OPTIONS.map((o) => (
            <button
              key={o.key}
              type="button"
              onClick={() => setMetric(o.key)}
              aria-pressed={o.key === metric}
              className="rounded-md px-2.5 py-1 text-xs font-medium"
              style={{
                border: "1px solid var(--border)",
                background: o.key === metric ? "var(--primary)" : "var(--surface)",
                color: o.key === metric ? "#fff" : "var(--ink-2)",
              }}
            >
              {o.label}
            </button>
          ))}
        </div>
      </div>

      <div className="mt-3 h-72 w-full">
        <ResponsiveContainer width="100%" height="100%">
          <BarChart data={rows} margin={{ top: 24, right: 16, bottom: 4, left: 0 }} barCategoryGap="22%">
            <defs>
              <pattern id="baselineHatch" width="8" height="8" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
                <rect width="8" height="8" fill="#e5e7eb" />
                <line x1="0" y1="0" x2="0" y2="8" stroke={BASELINE_COLOR} strokeWidth="3" />
              </pattern>
            </defs>
            <CartesianGrid stroke={THEME.grid} vertical={false} />
            <XAxis dataKey="name" tick={{ fill: THEME.tick, fontSize: 12 }} tickLine={false} axisLine={{ stroke: THEME.axis }} />
            <YAxis
              // R² can be negative (worse than predicting the mean): leave room below 0 for the bar's label.
              domain={metric === "r2" ? [(min: number) => (min < 0 ? Math.floor((min - 0.15) * 4) / 4 : 0), 1] : [0, "auto"]}
              ticks={metric === "r2" ? r2Ticks(rows) : undefined}
              tick={{ fill: THEME.tick, fontSize: 12 }}
              tickLine={false}
              axisLine={false}
              width={48}
              tickFormatter={(v: number) => (metric === "r2" ? v.toFixed(2) : String(Math.round(v)))}
            />
            <ReferenceLine y={0} stroke={THEME.axis} />
            <ReferenceLine x="" stroke="#9ca3af" strokeDasharray="4 4" />
            <Tooltip
              cursor={{ fill: "rgba(0,0,0,0.03)" }}
              content={({ active, payload }) => {
                const row = payload?.[0]?.payload as BarRow | undefined;
                if (!active || !row || row.value == null) return null;
                const label =
                  row.key === "baseline" ? `${BASELINE_LABEL} (${BASELINE_SUB})` : MODEL_LABELS[row.key as ModelKey];
                return (
                  <div
                    className="rounded-lg px-3 py-2 text-xs shadow-sm"
                    style={{ background: THEME.surface, border: "1px solid var(--border)", color: THEME.ink }}
                  >
                    <div className="font-medium">{label}</div>
                    <div className="mt-1 tabular-nums">
                      {opt.label}: {fmt(row.value)}
                    </div>
                  </div>
                );
              }}
            />
            <Bar dataKey="value" radius={[4, 4, 0, 0]} isAnimationActive={false}>
              {rows.map((r) => (
                <Cell
                  key={r.key}
                  fill={r.key === "baseline" ? "url(#baselineHatch)" : r.key === "gap" ? "transparent" : MODEL_COLORS[r.key]}
                  stroke={r.key === "baseline" ? BASELINE_COLOR : undefined}
                  strokeDasharray={r.key === "baseline" ? "4 2" : undefined}
                />
              ))}
              <LabelList
                dataKey="value"
                position="top"
                formatter={(v: unknown) => (typeof v === "number" ? fmt(v) : "")}
                style={{ fill: THEME.ink, fontSize: 11 }}
              />
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>

      <div className="mt-2 flex flex-wrap items-center justify-center gap-x-6 gap-y-1 text-sm" style={{ color: "var(--ink-2)" }}>
        <span className="text-xs uppercase tracking-wide" style={{ color: "var(--muted)" }}>
          Neural networks
        </span>
        {ALL_MODELS.map((k) => (
          <span key={k} className="flex items-center gap-2">
            <span aria-hidden className="inline-block h-3 w-3 rounded-sm" style={{ background: MODEL_COLORS[k] }} />
            {MODEL_LABELS[k]}
          </span>
        ))}
        <span className="text-xs uppercase tracking-wide" style={{ color: "var(--muted)" }}>
          Reference
        </span>
        <span className="flex items-center gap-2" style={{ color: BASELINE_COLOR }}>
          <span
            aria-hidden
            className="inline-block h-3 w-3 rounded-sm"
            style={{ background: `repeating-linear-gradient(45deg, ${BASELINE_COLOR} 0 2px, #e5e7eb 2px 5px)` }}
          />
          {BASELINE_LABEL} ({BASELINE_SUB})
        </span>
      </div>
    </Card>
  );
}
