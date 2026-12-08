import type { FeatureKey, ModelKey, StockArtifact } from "@/lib/types";
import { MODEL_COLORS, MODEL_KEYS, MODEL_SHORT, TABLE_CLASS, TD_CLASS, TH_CLASS } from "./ui";

type Metric = "rmse" | "mae" | "mape" | "r2";

/** "0.912 ± 0.010" (mean ± standard deviation over the seeds). */
function meanStd(data: StockArtifact, feature: FeatureKey, m: ModelKey, k: Metric, digits = 3) {
  const mean = data.features[feature].metrics[m][k];
  const sd = data.features[feature].metricsStd[m][k];
  return `${mean.toFixed(digits)} ± ${sd.toFixed(digits)}`;
}

/** Model Performance: test-period metrics for the selected feature set, mean ± std over the seeds. */
export function MetricsTable({ data, feature }: { data: StockArtifact; feature: FeatureKey }) {
  const metrics = data.features[feature].metrics;
  const best = (k: Metric) => {
    const values = MODEL_KEYS.map((m) => metrics[m][k]);
    return k === "r2" ? Math.max(...values) : Math.min(...values);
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
              {(["rmse", "mae", "mape", "r2"] as const).map((k) => (
                <td key={k} className={TD_CLASS}>
                  {metrics[m][k] === best(k) ? <b>{meanStd(data, feature, m, k)}</b> : meanStd(data, feature, m, k)}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
      <p className="mt-2 text-xs" style={{ color: "var(--muted)" }}>
        Mean ± standard deviation over {data.seeds.length} seeds ({data.seeds.join(", ")}). Bold = best mean in the column.
      </p>
    </div>
  );
}

/** Feature Set Comparison (ablation): mean R² and RMSE for price only and for price + transcript tone. */
export function FeatureComparisonTable({ data }: { data: StockArtifact }) {
  const cell = (r: FeatureKey, m: ModelKey, k: Metric) => `${data.features[r].metrics[m][k].toFixed(3)} ± ${data.features[r].metricsStd[m][k].toFixed(3)}`;
  return (
    <div className="overflow-x-auto">
      <table className={TABLE_CLASS}>
        <thead>
          <tr>
            <th className={TH_CLASS} rowSpan={2}>Model</th>
            <th className={TH_CLASS} colSpan={2}>RMSE</th>
            <th className={TH_CLASS} colSpan={2}>MAE</th>
            <th className={TH_CLASS} colSpan={2}>R²</th>
          </tr>
          <tr>
            {["Price only", "Price + tone", "Price only", "Price + tone", "Price only", "Price + tone"].map((h, i) => (
              <th key={`${h}-${i}`} className={TH_CLASS} style={{ fontWeight: 500, color: "var(--muted)" }}>{h}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {MODEL_KEYS.map((m) => (
            <tr key={m}>
              <td className={TD_CLASS} style={{ color: MODEL_COLORS[m], fontWeight: 600 }}>{MODEL_SHORT[m]}</td>
              <td className={TD_CLASS}>{cell("price", m, "rmse")}</td>
              <td className={TD_CLASS}>{cell("price+transcript", m, "rmse")}</td>
              <td className={TD_CLASS}>{cell("price", m, "mae")}</td>
              <td className={TD_CLASS}>{cell("price+transcript", m, "mae")}</td>
              <td className={TD_CLASS}>{cell("price", m, "r2")}</td>
              <td className={TD_CLASS}>{cell("price+transcript", m, "r2")}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="mt-2 text-xs" style={{ color: "var(--muted)" }}>
        Mean ± standard deviation over {data.seeds.length} seeds. Same models, same split; only the input differs.
      </p>
    </div>
  );
}
