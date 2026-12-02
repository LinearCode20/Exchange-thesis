"use client";

import { useEffect, useState } from "react";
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

const MODELS: ModelKey[] = ["srnn", "gru", "lstm"];

/** Predicted vs actual price, for the latest forecast. Days without an actual price show "Pending". */
export default function TrackingCard({ symbol }: { symbol: string }) {
  const [tracking, setTracking] = useState<TrackingResponse | null>(null);
  const [failed, setFailed] = useState(false);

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

  const snapshot = tracking?.snapshots[tracking.snapshots.length - 1];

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

  const chartData = snapshot.rows.map((r) => ({
    t: r.date,
    actual: r.actual ?? undefined,
    gru: r.predicted.gru,
  }));

  return (
    <Card>
      <CardTitle>Predicted vs Actual (forecast made {fmtDate(snapshot.madeOn)})</CardTitle>
      <p className="mt-1 text-sm" style={{ color: "var(--muted)" }}>
        {snapshot.evaluatedDays} of {snapshot.rows.length} forecast days have an actual price so far. Future
        dates stay &quot;Pending&quot; until the market closes on that day.
      </p>

      <div className="mt-4 h-64">
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={chartData} margin={{ top: 8, right: 16, left: 0, bottom: 0 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" />
            <XAxis dataKey="t" tick={{ fontSize: 11 }} minTickGap={24} />
            <YAxis domain={["auto", "auto"]} tick={{ fontSize: 11 }} />
            <Tooltip />
            <Legend />
            <Line type="monotone" dataKey="actual" name="Actual" stroke="#111" strokeWidth={2} dot={false} connectNulls={false} />
            <Line type="monotone" dataKey="gru" name={`Predicted (${MODEL_LABELS.gru})`} stroke={MODEL_COLORS.gru} strokeWidth={2} strokeDasharray="6 4" dot={false} />
          </LineChart>
        </ResponsiveContainer>
      </div>

      <div className="mt-4 overflow-x-auto">
        <table className="w-full min-w-[640px] text-sm">
          <thead>
            <tr style={{ color: "var(--muted)" }}>
              {["Day", "Date", "Actual", ...MODELS.map((m) => `${MODEL_LABELS[m]} predicted`), "GRU error %"].map((h) => (
                <th key={h} className="px-2 py-2 text-left font-medium first:pl-0">
                  {h}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {snapshot.rows.slice(0, 20).map((r) => (
              <tr key={r.date} className="border-t" style={{ borderColor: "var(--border)" }}>
                <td className="px-2 py-2 pl-0 tabular-nums">{r.day}</td>
                <td className="px-2 py-2 tabular-nums">{fmtDate(r.date)}</td>
                <td className="px-2 py-2 tabular-nums">{r.actual == null ? <span style={{ color: "var(--muted)" }}>Pending</span> : money(r.actual)}</td>
                {MODELS.map((m) => (
                  <td key={m} className="px-2 py-2 tabular-nums">{money(r.predicted[m])}</td>
                ))}
                <td className="px-2 py-2 tabular-nums">
                  {r.errors ? `${r.errors.gru.pctError.toFixed(2)}%` : "—"}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
        {snapshot.rows.length > 20 && (
          <p className="mt-2 text-xs" style={{ color: "var(--muted)" }}>Showing the first 20 of {snapshot.rows.length} days.</p>
        )}
      </div>
    </Card>
  );
}
