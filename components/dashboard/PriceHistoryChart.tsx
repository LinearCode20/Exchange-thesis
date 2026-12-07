"use client";

import { CartesianGrid, Line, LineChart, ReferenceArea, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import type { FeatureResult, ModelKey, StockArtifact } from "@/lib/types";
import { MODEL_COLORS, MODEL_KEYS, MODEL_SHORT, fmtDate, money } from "./ui";

/**
 * Full history (black) with the model predictions drawn over the testing period (dashed).
 * The green band is the testing period, as in the prototype.
 */
export default function PriceHistoryChart({
  data,
  result,
  model,
}: {
  data: StockArtifact;
  result: FeatureResult;
  model: ModelKey | "all";
}) {
  const shown = model === "all" ? MODEL_KEYS : [model];
  const predicted = new Map<string, Record<ModelKey, number>>();
  result.test.dates.forEach((d, i) => {
    predicted.set(d, { srnn: result.test.srnn[i], gru: result.test.gru[i], lstm: result.test.lstm[i] });
  });
  const rows = data.history.dates.map((d, i) => {
    const row: Record<string, string | number | undefined> = { date: d, actual: data.history.close[i] };
    const p = predicted.get(d);
    for (const k of MODEL_KEYS) row[k] = p?.[k];
    return row;
  });
  return (
    <div className="h-80">
      <ResponsiveContainer width="100%" height="100%">
        <LineChart data={rows} margin={{ top: 16, right: 16, left: 0, bottom: 0 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" />
          <XAxis dataKey="date" tick={{ fontSize: 11 }} minTickGap={48} tickFormatter={(v: string) => v.slice(0, 4)} />
          <YAxis tick={{ fontSize: 11 }} domain={["auto", "auto"]} tickFormatter={(v: number) => `$${Math.round(v)}`} width={60} />
          <Tooltip labelFormatter={(v) => fmtDate(String(v))} formatter={(v, name) => [money(Number(v)), String(name)]} />
          <ReferenceArea x1={data.split.testStart} x2={data.split.testEnd} fill="var(--test-band)" fillOpacity={0.9} ifOverflow="extendDomain" label={{ value: "Testing 20%", position: "insideTopRight", fontSize: 12, fill: "#166534" }} />
          <Line type="monotone" dataKey="actual" name="Actual" stroke="var(--ink)" strokeWidth={1.8} dot={false} isAnimationActive={false} />
          {shown.map((k) => (
            <Line
              key={k}
              type="monotone"
              dataKey={k}
              name={`${MODEL_SHORT[k]} predicted`}
              stroke={MODEL_COLORS[k]}
              strokeWidth={2}
              strokeDasharray="5 3"
              dot={false}
              connectNulls={false}
              isAnimationActive={false}
            />
          ))}
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}
