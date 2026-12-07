import type { FeatureResult } from "@/lib/types";
import { MODEL_COLORS, MODEL_KEYS, MODEL_SHORT, TABLE_CLASS, TD_CLASS, TH_CLASS, fmtDate, money } from "./ui";

/** Test-Period Prediction Table: every testing day with the actual close and each model's prediction. */
export default function PredictionTable({ result }: { result: FeatureResult }) {
  return (
    <div className="max-h-[460px] overflow-auto">
      <table className={TABLE_CLASS}>
        <thead className="sticky top-0" style={{ background: "var(--surface)" }}>
          <tr>
            <th className={TH_CLASS}>Date</th>
            <th className={TH_CLASS}>Actual</th>
            {MODEL_KEYS.map((m) => (
              <th key={m} className={TH_CLASS} style={{ color: MODEL_COLORS[m] }}>{MODEL_SHORT[m]} predicted</th>
            ))}
            {MODEL_KEYS.map((m) => (
              <th key={`${m}-err`} className={TH_CLASS}>{MODEL_SHORT[m]} error</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {result.test.dates.map((d, i) => {
            const actual = result.test.actual[i];
            return (
              <tr key={d}>
                <td className={TD_CLASS}>{fmtDate(d)}</td>
                <td className={TD_CLASS}>{money(actual)}</td>
                {MODEL_KEYS.map((m) => (
                  <td key={m} className={TD_CLASS}>{money(result.test[m][i])}</td>
                ))}
                {MODEL_KEYS.map((m) => {
                  const pct = ((result.test[m][i] - actual) / actual) * 100;
                  return (
                    <td key={`${m}-err`} className={TD_CLASS} style={{ color: Math.abs(pct) > 5 ? "#dc2626" : "var(--ink-2)" }}>
                      {pct >= 0 ? "+" : ""}{pct.toFixed(2)}%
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
