import type { FeatureKey, ModelKey, StockArtifact } from "@/lib/types";
import { MODEL_COLORS, MODEL_KEYS, MODEL_SHORT, TABLE_CLASS, TD_CLASS, TH_CLASS } from "./ui";

/** Model Performance: test-period metrics for the selected feature set. Best value per column in bold. */
export function MetricsTable({ data, feature }: { data: StockArtifact; feature: FeatureKey }) {
  const metrics = data.features[feature].metrics;
  const best = (k: "rmse" | "mae" | "mape" | "r2") => {
    const values = MODEL_KEYS.map((m) => metrics[m][k]);
    return k === "r2" ? Math.max(...values) : Math.min(...values);
  };
  const cell = (m: ModelKey, k: "rmse" | "mae" | "mape" | "r2") => {
    const text = metrics[m][k].toFixed(3);
    return metrics[m][k] === best(k) ? <b>{text}</b> : text;
  };
  return (
    <div className="overflow-x-auto">
      <table className={TABLE_CLASS}>
        <thead>
          <tr>
            {["Model", "RMSE", "MAE", "MAPE %", "R²"].map((h) => (
              <th key={h} className={TH_CLASS}>{h}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {MODEL_KEYS.map((m) => (
            <tr key={m}>
              <td className={TD_CLASS} style={{ color: MODEL_COLORS[m], fontWeight: 600 }}>{MODEL_SHORT[m]}</td>
              <td className={TD_CLASS}>{cell(m, "rmse")}</td>
              <td className={TD_CLASS}>{cell(m, "mae")}</td>
              <td className={TD_CLASS}>{cell(m, "mape")}</td>
              <td className={TD_CLASS}>{cell(m, "r2")}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

/** Feature Set Comparison (ablation): each metric for price only and for price + transcript tone. */
export function FeatureComparisonTable({ data }: { data: StockArtifact }) {
  const price = data.features.price.metrics;
  const tone = data.features["price+transcript"].metrics;
  return (
    <div className="overflow-x-auto">
      <table className={TABLE_CLASS}>
        <thead>
          <tr>
            <th className={TH_CLASS} rowSpan={2}>Model</th>
            <th className={TH_CLASS} colSpan={2}>RMSE</th>
            <th className={TH_CLASS} colSpan={2}>MAE</th>
            <th className={TH_CLASS} colSpan={2}>MAPE %</th>
            <th className={TH_CLASS} colSpan={2}>R²</th>
          </tr>
          <tr>
            {["Price only", "Price + tone", "Price only", "Price + tone", "Price only", "Price + tone", "Price only", "Price + tone"].map((h, i) => (
              <th key={`${h}-${i}`} className={TH_CLASS} style={{ fontWeight: 500, color: "var(--muted)" }}>{h}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {MODEL_KEYS.map((m) => (
            <tr key={m}>
              <td className={TD_CLASS} style={{ color: MODEL_COLORS[m], fontWeight: 600 }}>{MODEL_SHORT[m]}</td>
              {(["rmse", "mae", "mape", "r2"] as const).flatMap((k) => [
                <td key={`${m}-${k}-p`} className={TD_CLASS}>{price[m][k].toFixed(3)}</td>,
                <td key={`${m}-${k}-t`} className={TD_CLASS}>{tone[m][k].toFixed(3)}</td>,
              ])}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
