/** Shared types for the artifacts written by ml/run.py (data/results/<SYMBOL>.json). */

export type ModelKey = "srnn" | "gru" | "lstm";
export type FeatureKey = "price" | "price+transcript";

export interface ModelMetrics {
  rmse: number;
  mae: number;
  mape: number;
  r2: number;
}

/** One earnings call, with the tone used by the model. */
export interface CallRecord {
  year: number;
  quarter: number;
  fiscalDateEnding: string;
  /** Real report date from Alpha Vantage. The tone applies from the next trading day. */
  callDate: string;
  reportTime: string;
  positive: number;
  negative: number;
  uncertainty: number;
  /** Loughran–McDonald tone of the call: (positive − negative) / (positive + negative). */
  toneRaw: number;
  /** Tone relative to the company's earlier calls (z-score); null until 4 earlier calls exist. */
  toneZ: number | null;
  /** Value the model uses: toneZ clipped at ±3 and scaled to [−1, +1]; 0 when toneZ is null. */
  tone: number;
}

/** Results for one input feature set. */
export interface FeatureResult {
  metrics: Record<ModelKey, ModelMetrics>;
  /** Testing segment (last 20% of days): actual closes and each model's one-step predictions. */
  test: {
    dates: string[];
    actual: number[];
    srnn: number[];
    gru: number[];
    lstm: number[];
  };
}

export interface StockArtifact {
  symbol: string;
  companyName: string;
  currency: string;
  generatedAt: string;
  framework: string;
  config: {
    window: number;
    hidden: number;
    epochs: number;
    batch: number;
    lr: number;
    splitPct: number;
    clipNorm: number;
    seed: number;
  };
  dataPeriod: { start: string; end: string; years: number };
  records: number;
  split: {
    trainRecords: number;
    testRecords: number;
    trainStart: string;
    trainEnd: string;
    testStart: string;
    testEnd: string;
  };
  history: { dates: string[]; close: number[]; volume: number[] };
  calls: CallRecord[];
  features: Record<FeatureKey, FeatureResult>;
  stats: { annualVolPct: number; totalChangePct: number; minClose: number; maxClose: number };
}
