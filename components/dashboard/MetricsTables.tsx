import type { FeatureKey, ModelKey, StockArtifact } from "@/lib/types";
import { Badge, MODEL_COLORS, MODEL_KEYS, MODEL_LABELS } from "./ui";

const TH = "px-3 py-2.5 text-left text-xs font-medium uppercase tracking-wide";
const TD = "px-3 py-3 tabular-nums";

/** Test-set metrics for the selected feature set. The best value in each column is highlighted. */
export function MetricsTable({ data, feature }: { data: StockArtifact; feature: FeatureKey }) {
  const metrics = data.features[feature].metrics;
  const best = (k: "rmse" | "mae" | "mape" | "r2") => {
    const values = MODEL_KEYS.map((m) => metrics[m][k]);
    return k === "r2" ? Math.max(...values) : Math.min(...values);
  };
  return (
    <div className="overflow-x-auto rounded-xl" style={{ border: "1px solid var(--border)" }}>
      <table className="w-full min-w-[480px] text-sm">
        <thead style={{ background: "var(--wash)", color: "var(--muted)" }}>
          <tr>
            <th className={TH}>Model</th>
            <th className={TH}>RMSE ($)</th>
            <th className={TH}>MAE ($)</th>
            <th className={TH}>MAPE (%)</th>
            <th className={TH}>R²</th>
          </tr>
        </thead>
        <tbody>
          {MODEL_KEYS.map((m: ModelKey) => (
            <tr key={m} className="border-t transition-colors hover:bg-[var(--wash)]" style={{ borderColor: "var(--border)" }}>
              <td className="px-3 py-3">
                <span className="flex items-center gap-2 font-semibold" style={{ color: "var(--ink)" }}>
                  <span className="h-2.5 w-2.5 rounded-full" style={{ background: MODEL_COLORS[m] }} />
                  {MODEL_LABELS[m]}
                </span>
              </td>
              {(["rmse", "mae", "mape", "r2"] as const).map((k) => (
                <td key={k} className={TD}>
                  {metrics[m][k] === best(k) ? <Badge tone="good">{metrics[m][k].toFixed(k === "r2" ? 4 : 2)}</Badge> : metrics[m][k].toFixed(k === "r2" ? 4 : 2)}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

/** Same model with and without the transcript tone: does the extra input change the test R²? */
export function FeatureComparisonTable({ data }: { data: StockArtifact }) {
  const price = data.features.price.metrics;
  const withTone = data.features["price+transcript"].metrics;
  return (
    <div className="overflow-x-auto rounded-xl" style={{ border: "1px solid var(--border)" }}>
      <table className="w-full min-w-[560px] text-sm">
        <thead style={{ background: "var(--wash)", color: "var(--muted)" }}>
          <tr>
            <th className={TH}>Model</th>
            <th className={TH}>R² price</th>
            <th className={TH}>R² price + tone</th>
            <th className={TH}>Change</th>
            <th className={TH}>RMSE price</th>
            <th className={TH}>RMSE price + tone</th>
          </tr>
        </thead>
        <tbody>
          {MODEL_KEYS.map((m) => {
            const delta = withTone[m].r2 - price[m].r2;
            return (
              <tr key={m} className="border-t transition-colors hover:bg-[var(--wash)]" style={{ borderColor: "var(--border)" }}>
                <td className="px-3 py-3 font-semibold" style={{ color: MODEL_COLORS[m] }}>{MODEL_LABELS[m]}</td>
                <td className={TD}>{price[m].r2.toFixed(4)}</td>
                <td className={TD}>{withTone[m].r2.toFixed(4)}</td>
                <td className={TD}>
                  <Badge tone={delta > 0 ? "good" : delta < 0 ? "bad" : "neutral"}>
                    {delta >= 0 ? "+" : ""}{delta.toFixed(4)}
                  </Badge>
                </td>
                <td className={TD}>{price[m].rmse.toFixed(2)}</td>
                <td className={TD}>{withTone[m].rmse.toFixed(2)}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}
