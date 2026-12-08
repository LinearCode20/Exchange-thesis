/** Shared types for the results written by ml/run.py (data/results/<SYMBOL>.json). */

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
  /** Loughran–McDonald tone: (positive − negative) / (positive + negative). */
  toneRaw: number;
  /** Tone relative to the company's earlier calls (z-score); null until enough earlier calls exist. */
  toneZ: number | null;
  /** Value the model reads: toneZ clipped at ±3 and scaled to [−1, +1]; 0 when toneZ is null. */
  tone: number;
}

/** One epoch of training: MSE on the training windows and on the validation windows. */
export interface EpochLoss {
  epoch: number;
  trainMse: number;
  valMse: number;
}

/** Results for one input feature set. */
export interface FeatureResult {
  /** Mean over the seeds (see StockArtifact.seeds). */
  metrics: Record<ModelKey, ModelMetrics>;
  /** Sample standard deviation over the seeds. */
  metricsStd: Record<ModelKey, ModelMetrics>;
  /** Metrics of every seed, in the order of StockArtifact.seeds. */
  perSeed: Record<ModelKey, (ModelMetrics & { seed: number; bestEpoch: number })[]>;
  /** Loss curves of every seed (history, best epoch). */
  loss: Record<ModelKey, { seed: number; bestEpoch: number; history: EpochLoss[] }[]>;
  /** Testing segment from the first seed: actual closes and each model's one-step predictions. */
  test: {
    dates: string[];
    actual: number[];
    srnn: number[];
    gru: number[];
    lstm: number[];
  };
}

export interface TranscriptCoverage {
  calls: number;
  expectedQuarters: number | null;
  daysWithoutToneSignal: number;
  callsWithoutRelativeTone: number;
  warnings: string[];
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
    valPct: number;
    clipNorm: number;
    seed: number;
  };
  seeds: number[];
  dataPeriod: { start: string; end: string; years: number };
  records: number;
  split: {
    trainRecords: number;
    validationRecords: number;
    testRecords: number;
    trainStart: string;
    trainEnd: string;
    validationStart: string;
    validationEnd: string;
    testStart: string;
    testEnd: string;
  };
  history: { dates: string[]; close: number[]; volume: number[] };
  calls: CallRecord[];
  transcriptCoverage: TranscriptCoverage;
  features: Record<FeatureKey, FeatureResult>;
  stats: { annualVolPct: number; totalChangePct: number; minClose: number; maxClose: number };
}
