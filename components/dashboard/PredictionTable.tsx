import type { FeatureResult } from "@/lib/types";
import { Badge, MODEL_COLORS, MODEL_KEYS, MODEL_SHORT, fmtDate, money } from "./ui";

/** Every testing day: actual close, each model's prediction, and each model's error in %. */
export default function PredictionTable({ result }: { result: FeatureResult }) {
  return (
    <div className="max-h-[460px] overflow-auto rounded-xl" style={{ border: "1px solid var(--border)" }}>
      <table className="w-full min-w-[760px] text-sm">
        <thead className="sticky top-0 z-10 text-xs uppercase tracking-wide" style={{ background: "var(--wash)", color: "var(--muted)" }}>
          <tr>
            <th className="px-3 py-2.5 text-left font-medium">Date</th>
            <th className="px-3 py-2.5 text-left font-medium">Actual</th>
            {MODEL_KEYS.map((m) => (
              <th key={m} className="px-3 py-2.5 text-left font-medium" style={{ color: MODEL_COLORS[m] }}>
                {MODEL_SHORT[m]} predicted
              </th>
            ))}
            {MODEL_KEYS.map((m) => (
              <th key={`${m}-err`} className="px-3 py-2.5 text-right font-medium">
                {MODEL_SHORT[m]} error
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {result.test.dates.map((d, i) => {
            const actual = result.test.actual[i];
            return (
              <tr key={d} className="border-t transition-colors hover:bg-[var(--wash)]" style={{ borderColor: "var(--border)" }}>
                <td className="px-3 py-2 tabular-nums" style={{ color: "var(--ink-2)" }}>{fmtDate(d)}</td>
                <td className="px-3 py-2 font-semibold tabular-nums">{money(actual)}</td>
                {MODEL_KEYS.map((m) => (
                  <td key={m} className="px-3 py-2 tabular-nums">{money(result.test[m][i])}</td>
                ))}
                {MODEL_KEYS.map((m) => {
                  const pct = ((result.test[m][i] - actual) / actual) * 100;
                  return (
                    <td key={`${m}-err`} className="px-3 py-2 text-right">
                      <Badge tone={Math.abs(pct) > 5 ? "bad" : "neutral"}>
                        {pct >= 0 ? "+" : ""}{pct.toFixed(2)}%
                      </Badge>
                    </td>
                  );
                })}
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}
