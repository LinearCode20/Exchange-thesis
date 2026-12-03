"use client";

import { useEffect, useMemo, useState } from "react";
import { CartesianGrid, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { Card, CardTitle, MODEL_COLORS, MODEL_LABELS, fmtDate, money } from "./ui";
import type { ModelKey } from "@/lib/types";

interface TrackingRow {
  day: number;
  date: string;
  predicted: Record<ModelKey, number>;
  actual: number | null;
  status: "actual" | "pending";
  errors: Record<ModelKey, { error: number; pctError: number }> | null;
}

interface TrackingSnapshot {
  madeOn: string;
  features: string;
  evaluatedDays: number;
  rows: TrackingRow[];
}

interface TrackingResponse {
  symbol: string;
  generatedAt: string;
  snapshots: TrackingSnapshot[];
}

const signedMoney = (v: number) => `${v < 0 ? "−" : "+"}${money(Math.abs(v))}`;
const signedPct = (v: number) => `${v < 0 ? "−" : "+"}${Math.abs(v).toFixed(2)}%`;

/** MAE ($) and MAPE (%) over the forecast days that already have an actual price. */
function accuracy(rows: TrackingRow[], model: ModelKey) {
  const done = rows.filter((r) => r.errors);
  if (!done.length) return null;
  const mae = done.reduce((s, r) => s + Math.abs(r.errors![model].error), 0) / done.length;
  const mape = done.reduce((s, r) => s + Math.abs(r.errors![model].pctError), 0) / done.length;
  return { mae, mape, days: done.length };
}

/**
 * Predicted vs actual price for a saved forecast. Actual prices are filled in by
 * ml/track.py (daily GitHub Action) once each trading day has closed; until then
 * the day shows "Pending".
 */
export default function TrackingCard({ symbol, models }: { symbol: string; models: ModelKey[] }) {
  const [tracking, setTracking] = useState<TrackingResponse | null>(null);
  const [failed, setFailed] = useState(false);
  const [madeOn, setMadeOn] = useState<string | null>(null); // null = latest forecast

  useEffect(() => {
    // The parent gives this component a key per stock, so state starts fresh for each symbol.
    let cancelled = false;
    fetch(`/api/tracking?symbol=${encodeURIComponent(symbol)}`)
      .then((r) => (r.ok ? r.json() : Promise.reject(new Error(String(r.status)))))
      .then((data: TrackingResponse) => {
        if (!cancelled) setTracking(data);
      })
      .catch(() => {
        if (!cancelled) setFailed(true);
      });
    return () => {
      cancelled = true;
    };
  }, [symbol]);

  const snapshots = tracking?.snapshots ?? [];
  const snapshot = snapshots.find((s) => s.madeOn === madeOn) ?? snapshots[snapshots.length - 1];

  const chartData = useMemo(
    () =>
      (snapshot?.rows ?? []).map((r) => ({
        t: r.date,
        actual: r.actual ?? undefined,
        ...Object.fromEntries(models.map((m) => [m, r.predicted[m]])),
      })),
    [snapshot, models],
  );

  if (failed) {
    return (
      <Card>
        <CardTitle>Predicted vs Actual</CardTitle>
        <p className="mt-2 text-sm" style={{ color: "var(--muted)" }}>Tracking data is not available for {symbol}.</p>
      </Card>
    );
  }
  if (!snapshot) {
    return (
      <Card>
        <CardTitle>Predicted vs Actual</CardTitle>
        <p className="mt-2 text-sm" style={{ color: "var(--muted)" }}>Loading…</p>
      </Card>
    );
  }

  const nextPending = snapshot.rows.find((r) => r.actual == null);

  return (
    <Card>
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <CardTitle>Predicted vs Actual</CardTitle>
          <p className="mt-1 text-sm" style={{ color: "var(--muted)" }}>
            Forecast made with data up to {fmtDate(snapshot.madeOn)}. {snapshot.evaluatedDays} of {snapshot.rows.length}{" "}
            forecast days have an actual closing price so far
            {nextPending ? `; ${fmtDate(nextPending.date)} is next` : ""}. A day stays &quot;Pending&quot; until the
            market has closed on it.
          </p>
        </div>
        {snapshots.length > 1 && (
          <label className="text-xs" style={{ color: "var(--muted)" }}>
            Forecast
            <select
              value={snapshot.madeOn}
              onChange={(e) => setMadeOn(e.target.value)}
              className="ml-2 rounded-md px-2 py-1 text-sm"
              style={{ border: "1px solid var(--border)", color: "var(--ink)", background: "var(--surface)" }}
            >
              {[...snapshots].reverse().map((s, i) => (
                <option key={s.madeOn} value={s.madeOn}>
                  {fmtDate(s.madeOn)}
                  {i === 0 ? " (latest)" : ""} · {s.evaluatedDays}/{s.rows.length} actual
                </option>
              ))}
            </select>
          </label>
        )}
      </div>

      {/* Accuracy so far, per selected model */}
      <div className="mt-4 grid gap-3 sm:grid-cols-3">
        {models.map((m) => {
          const acc = accuracy(snapshot.rows, m);
          return (
            <div key={m} className="rounded-lg p-3" style={{ border: "1px solid var(--border)" }}>
              <div className="text-sm font-semibold" style={{ color: MODEL_COLORS[m] }}>
                {MODEL_LABELS[m]}
              </div>
              {acc ? (
                <div className="mt-1 text-sm tabular-nums">
                  MAE {money(acc.mae)} · MAPE {acc.mape.toFixed(2)}%
                  <span className="block text-xs" style={{ color: "var(--muted)" }}>
                    over {acc.days} day{acc.days === 1 ? "" : "s"} with an actual price
                  </span>
                </div>
              ) : (
                <div className="mt-1 text-sm" style={{ color: "var(--muted)" }}>
                  No actual prices yet
                </div>
              )}
            </div>
          );
        })}
      </div>

      <div className="mt-4 h-72">
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={chartData} margin={{ top: 8, right: 16, left: 0, bottom: 0 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" />
            <XAxis dataKey="t" tick={{ fontSize: 11 }} minTickGap={24} />
            <YAxis domain={["auto", "auto"]} tick={{ fontSize: 11 }} tickFormatter={(v: number) => `$${Math.round(v)}`} />
            <Tooltip formatter={(v) => money(Number(v))} />
            <Legend />
            <Line
              type="monotone"
              dataKey="actual"
              name="Actual"
              stroke={MODEL_COLORS.hist}
              strokeWidth={2.5}
              dot={{ r: 3 }}
              connectNulls={false}
            />
            {models.map((m) => (
              <Line
                key={m}
                type="monotone"
                dataKey={m}
                name={`Predicted ${MODEL_LABELS[m]}`}
                stroke={MODEL_COLORS[m]}
                strokeWidth={2}
                strokeDasharray="6 4"
                dot={false}
              />
            ))}
          </LineChart>
        </ResponsiveContainer>
      </div>

      <div className="mt-4 max-h-[520px] overflow-auto">
        <table className="w-full min-w-[640px] text-sm">
          <thead>
            <tr style={{ color: "var(--muted)" }}>
              {["Day", "Date", "Actual"].map((h) => (
                <th key={h} rowSpan={2} className="sticky top-0 px-2 py-2 text-left font-medium first:pl-0" style={{ background: "var(--surface)" }}>
                  {h}
                </th>
              ))}
              {models.map((m) => (
                <th key={m} colSpan={2} className="sticky top-0 px-2 pt-2 text-left font-medium" style={{ background: "var(--surface)", color: MODEL_COLORS[m] }}>
                  {MODEL_LABELS[m]}
                </th>
              ))}
            </tr>
            <tr style={{ color: "var(--muted)" }}>
              {models.flatMap((m) => [
                <th key={`${m}-p`} className="sticky top-8 px-2 pb-2 text-left text-xs font-medium" style={{ background: "var(--surface)" }}>
                  Predicted
                </th>,
                <th key={`${m}-e`} className="sticky top-8 px-2 pb-2 text-left text-xs font-medium" style={{ background: "var(--surface)" }}>
                  Error ($ / %)
                </th>,
              ])}
            </tr>
          </thead>
          <tbody>
            {snapshot.rows.map((r) => (
              <tr key={r.date} className="border-t" style={{ borderColor: "var(--border)" }}>
                <td className="px-2 py-2 pl-0 tabular-nums">{r.day}</td>
                <td className="px-2 py-2 tabular-nums">{fmtDate(r.date)}</td>
                <td className="px-2 py-2 tabular-nums">
                  {r.actual == null ? <span style={{ color: "var(--muted)" }}>Pending</span> : money(r.actual)}
                </td>
                {models.flatMap((m) => [
                  <td key={`${m}-p`} className="px-2 py-2 tabular-nums">{money(r.predicted[m])}</td>,
                  <td key={`${m}-e`} className="px-2 py-2 tabular-nums" style={{ color: r.errors ? undefined : "var(--muted)" }}>
                    {r.errors ? `${signedMoney(r.errors[m].error)} / ${signedPct(r.errors[m].pctError)}` : "—"}
                  </td>,
                ])}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="mt-2 text-xs" style={{ color: "var(--muted)" }}>
        Error = predicted − actual (positive means the model predicted too high). Actual prices are fetched after each
        market close.
      </p>
    </Card>
  );
}
