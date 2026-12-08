"use client";

import { CartesianGrid, Legend, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import type { FeatureResult, ModelKey } from "@/lib/types";
import { MODEL_COLORS, MODEL_KEYS, MODEL_SHORT } from "./ui";

/**
 * Training and validation MSE after every epoch (first seed). A validation curve that turns up while
 * the training curve keeps falling is overfitting; both curves staying high is underfitting.
 * The vertical line marks the epoch whose weights were kept (lowest validation MSE).
 */
export default function LossChart({ result, model }: { result: FeatureResult; model: ModelKey | "all" }) {
  const shown = model === "all" ? MODEL_KEYS : [model];
  const first = (m: ModelKey) => result.loss[m][0];
  const epochs = first("srnn")?.history.length ?? 0;
  const rows = Array.from({ length: epochs }, (_, i) => {
    const row: Record<string, number> = { epoch: i + 1 };
    for (const m of MODEL_KEYS) {
      const h = first(m)?.history[i];
      if (h) {
        row[`${m}Train`] = h.trainMse;
        row[`${m}Val`] = h.valMse;
      }
    }
    return row;
  });
  const bestEpochs = shown.map((m) => ({ m, epoch: first(m)?.bestEpoch })).filter((b) => b.epoch);

  return (
    <div className="h-72">
      <ResponsiveContainer width="100%" height="100%">
        <LineChart data={rows} margin={{ top: 12, right: 16, left: 0, bottom: 0 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" />
          <XAxis dataKey="epoch" tick={{ fontSize: 11 }} label={{ value: "epoch", position: "insideBottomRight", offset: -4, fontSize: 11 }} />
          <YAxis tick={{ fontSize: 11 }} domain={["auto", "auto"]} width={64} tickFormatter={(v: number) => v.toExponential(1)} />
          <Tooltip formatter={(v) => Number(v).toFixed(5)} labelFormatter={(v) => `epoch ${v}`} />
          <Legend wrapperStyle={{ fontSize: 12 }} />
          {bestEpochs.map((b) => (
            <ReferenceLine key={b.m} x={b.epoch} stroke={MODEL_COLORS[b.m]} strokeDasharray="2 4" />
          ))}
          {shown.map((m) => (
            <Line key={`${m}-train`} type="monotone" dataKey={`${m}Train`} name={`${MODEL_SHORT[m]} train`} stroke={MODEL_COLORS[m]} strokeWidth={1.5} strokeDasharray="5 3" dot={false} isAnimationActive={false} />
          ))}
          {shown.map((m) => (
            <Line key={`${m}-val`} type="monotone" dataKey={`${m}Val`} name={`${MODEL_SHORT[m]} validation`} stroke={MODEL_COLORS[m]} strokeWidth={2} dot={false} isAnimationActive={false} />
          ))}
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}
