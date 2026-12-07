"use client";

import { CartesianGrid, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import type { FeatureResult, ModelKey } from "@/lib/types";
import { MODEL_COLORS, MODEL_KEYS, MODEL_SHORT, fmtDate, money } from "./ui";

/** Actual closes vs predicted closes over the testing period (last 20% of days). */
export default function TestChart({ result, model }: { result: FeatureResult; model: ModelKey | "all" }) {
  const shown = model === "all" ? MODEL_KEYS : [model];
  const rows = result.test.dates.map((d, i) => {
    const row: Record<string, string | number> = { date: d, actual: result.test.actual[i] };
    for (const k of MODEL_KEYS) row[k] = result.test[k][i];
    return row;
  });
  return (
    <div className="h-80">
      <ResponsiveContainer width="100%" height="100%">
        <LineChart data={rows} margin={{ top: 8, right: 12, left: 0, bottom: 0 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" vertical={false} />
          <XAxis dataKey="date" tick={{ fontSize: 11, fill: "var(--muted)" }} axisLine={false} tickLine={false} minTickGap={48} tickFormatter={(v: string) => v.slice(0, 7)} />
          <YAxis tick={{ fontSize: 11, fill: "var(--muted)" }} axisLine={false} tickLine={false} domain={["auto", "auto"]} tickFormatter={(v: number) => `$${Math.round(v)}`} width={56} />
          <Tooltip
            contentStyle={{ borderRadius: 10, border: "1px solid var(--border)", fontSize: 12 }}
            labelFormatter={(v) => fmtDate(String(v))}
            formatter={(v, name) => [money(Number(v)), String(name)]}
          />
          <Legend iconType="plainline" wrapperStyle={{ fontSize: 12, paddingTop: 8 }} />
          <Line type="monotone" dataKey="actual" name="Actual" stroke="#111827" strokeWidth={2.2} dot={false} isAnimationActive={false} />
          {shown.map((k) => (
            <Line
              key={k}
              type="monotone"
              dataKey={k}
              name={`${MODEL_SHORT[k]} predicted`}
              stroke={MODEL_COLORS[k]}
              strokeWidth={1.8}
              strokeDasharray="5 3"
              dot={false}
              isAnimationActive={false}
            />
          ))}
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}
