"use client";

import type { DatasetIndex, ModelKey, QuoteResponse, StockArtifact } from "@/lib/types";
import {
  BASELINE_COLOR,
  BASELINE_LABEL,
  BASELINE_SUB,
  Card,
  CardTitle,
  MODEL_COLORS,
  MODEL_LABELS,
  fmtDate,
  fmtInt,
  money,
} from "./ui";
import { ALL_MODELS, FutureChart, MetricsComparisonChart, TestSetChart } from "./charts";
import { MetricsTableCard, PredictionTable } from "./tables";
import { InfoIcon } from "./icons";
import TrackingCard from "./TrackingCard";

/* ------------------------------- Data Info ------------------------------ */

export function DataInfoTab({
  data,
  index,
  quote,
}: {
  data: StockArtifact;
  index: DatasetIndex | null;
  quote: QuoteResponse | null;
}) {
  const cfg = data.config;
  return (
    <div className="grid gap-4 xl:grid-cols-2">
      <Card>
        <CardTitle>Dataset Overview</CardTitle>
        <dl className="mt-3 space-y-2 text-sm">
          {[
            ["Stock", `${data.symbol} — ${data.companyName}`],
            ["Stocks in study", "AAPL, MSFT, NVDA, TSLA (4)"],
            ["Data source", "Yahoo Finance (daily closes)"],
            ["Frequency", "1 trading day"],
            ["Period", `${data.dataPeriod.start} → ${data.dataPeriod.end} (${data.dataPeriod.years} years)`],
            ["Total records", `${fmtInt(data.records)} daily records`],
            ["Input window", `${cfg.window} trading days`],
            ["Prediction horizon", `${cfg.horizon} trading days`],
            ["Model inputs", data.features === "price+transcript" ? "Close price + earnings-call tone" : "Close price only"],
            ["Baseline model", "SRNN (Simple RNN)"],
            ["Proposed models", "GRU & LSTM"],
          ].map(([k, v]) => (
            <div key={k} className="flex justify-between gap-4 border-b pb-2 last:border-0" style={{ borderColor: "var(--border)" }}>
              <dt style={{ color: "var(--muted)" }}>{k}</dt>
              <dd className="text-right font-medium">{v}</dd>
            </div>
          ))}
        </dl>
        {quote && (
          <p className="mt-4 rounded-lg p-3 text-sm" style={{ background: "var(--primary-soft)" }}>
            <span style={{ color: "var(--muted)" }}>Live rate (Yahoo): </span>
            <span className="font-semibold">{money(quote.price)}</span>{" "}
            <span style={{ color: quote.changePct >= 0 ? "#059669" : "#dc2626" }}>
              {quote.changePct >= 0 ? "+" : ""}
              {quote.changePct.toFixed(2)}%
            </span>{" "}
            <span style={{ color: "var(--muted)" }}>as of {fmtDate(quote.marketTime.slice(0, 10))}</span>
          </p>
        )}
      </Card>

      <Card>
        <CardTitle>Train / Test Split</CardTitle>
        <div className="mt-3 grid grid-cols-2 gap-3 text-sm">
          <div className="rounded-lg p-3" style={{ background: "var(--primary-soft)" }}>
            <div className="text-2xl font-bold" style={{ color: "var(--primary)" }}>
              {cfg.splitPct}%
            </div>
            <div className="font-medium">Training — {fmtInt(data.split.trainRecords)} records</div>
            <div className="text-xs" style={{ color: "var(--muted)" }}>
              last {cfg.valPct ?? 10}% held out for validation (≈{valSharePct(cfg)}% of all data)
            </div>
            <div className="text-xs" style={{ color: "var(--muted)" }}>
              {data.split.trainStart} → {data.split.trainEnd}
            </div>
          </div>
          <div className="rounded-lg p-3" style={{ background: "#fff7ed" }}>
            <div className="text-2xl font-bold" style={{ color: "#ea580c" }}>
              {100 - cfg.splitPct}%
            </div>
            <div className="font-medium">Testing — {fmtInt(data.split.testRecords)} records</div>
            <div className="text-xs" style={{ color: "var(--muted)" }}>
              {data.split.testStart} → {data.split.testEnd}
            </div>
          </div>
        </div>
        <ul className="mt-4 list-disc space-y-1.5 pl-5 text-sm" style={{ color: "var(--ink-2)" }}>
          <li>Chronological split — the test segment always lies strictly after the training segment.</li>
          <li>MinMax scaling is fitted on the training closes only; test prices are transformed with the same scaler (no data leakage).</li>
          <li>Test metrics are one-step-ahead predictions; the {cfg.horizon}-day forecast is generated iteratively from the last {cfg.window} closes.</li>
        </ul>
      </Card>

      <Card className="xl:col-span-2">
        <CardTitle>Earnings-Call Features (tone)</CardTitle>
        {(data.transcriptCalls ?? []).length === 0 ? (
          <p className="mt-2 text-sm" style={{ color: "var(--muted)" }}>
            No earnings-call transcripts are loaded for {data.symbol} yet, so the tone is neutral (0) on every
            day and the transcript model is effectively price-only.
          </p>
        ) : (
          <>
            <p className="mt-1 text-sm" style={{ color: "var(--muted)" }}>
              Each call is scored with a finance word list: tone ∈ [−1, +1] (positive − negative words, relative
              to all sentiment words). The tone is applied from the trading day <em>after</em> the call and held
              until the next one, so the model never sees a call before it happened.
            </p>
            <div className="mt-3 overflow-x-auto">
              <table className="w-full min-w-[520px] text-sm">
                <thead>
                  <tr style={{ color: "var(--muted)" }}>
                    {["Quarter", "Call date", "Tone", "Uncertainty", "Date source"].map((h) => (
                      <th key={h} className="px-2 py-2 text-left font-medium first:pl-0">
                        {h}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {(data.transcriptCalls ?? []).map((c) => (
                    <tr key={`${c.year}Q${c.quarter}`} className="border-t" style={{ borderColor: "var(--border)" }}>
                      <td className="px-2 py-2.5 pl-0 font-semibold">
                        {c.year} Q{c.quarter}
                      </td>
                      <td className="px-2 py-2.5 tabular-nums">{c.callDate}</td>
                      <td className="px-2 py-2.5 tabular-nums" style={{ color: c.tone >= 0 ? "#059669" : "#dc2626" }}>
                        {c.tone >= 0 ? "+" : ""}
                        {c.tone.toFixed(2)}
                      </td>
                      <td className="px-2 py-2.5 tabular-nums">{(c.uncertainty * 100).toFixed(2)}%</td>
                      <td className="px-2 py-2.5" style={{ color: "var(--muted)" }}>
                        {c.dateSource === "response" ? "from source" : "estimated (fiscal quarter end + 45 days)"}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </>
        )}
      </Card>

      <Card className="xl:col-span-2">
        <CardTitle>Stock Selection Criteria</CardTitle>
        <p className="mt-1 text-sm" style={{ color: "var(--muted)" }}>
          Stocks chosen for high intraday volatility and high long-run price fluctuation, so the models are
          evaluated under different behaviours.
        </p>
        <div className="mt-3 overflow-x-auto">
          <table className="w-full min-w-[640px] text-sm">
            <thead>
              <tr style={{ color: "var(--muted)" }}>
                {["Symbol", "Company", "Annual Volatility", "10Y Change", "Price Range", "Selection"].map((h) => (
                  <th key={h} className="px-2 py-2 text-left font-medium first:pl-0">
                    {h}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {(index?.stocks ?? []).map((s) => (
                <tr key={s.symbol} className="border-t" style={{ borderColor: "var(--border)" }}>
                  <td className="px-2 py-2.5 pl-0 font-semibold" style={{ color: s.symbol === data.symbol ? "var(--primary)" : "var(--ink)" }}>
                    {s.symbol}
                  </td>
                  <td className="px-2 py-2.5">{s.name}</td>
                  <td className="px-2 py-2.5 tabular-nums">{s.stats.annualVolPct.toFixed(1)}%</td>
                  <td className="px-2 py-2.5 tabular-nums">+{s.stats.totalChangePct.toFixed(0)}%</td>
                  <td className="px-2 py-2.5 tabular-nums">
                    ${s.stats.minClose} – ${s.stats.maxClose}
                  </td>
                  <td className="px-2 py-2.5" style={{ color: "var(--muted)" }}>
                    High volatility · High fluctuation
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Card>
    </div>
  );
}

/* -------------------------------- Models -------------------------------- */

/** Validation share of ALL data, in %: the last valPct% of the train segment. */
function valSharePct(cfg: StockArtifact["config"]): number {
  return Math.round((cfg.splitPct * (cfg.valPct ?? 10)) / 100);
}

export function ModelsTab({ data }: { data: StockArtifact }) {
  const cfg = data.config;
  const hp: [string, string][] = [
    ["Input window", `${cfg.window} trading days`],
    ["Hidden units", String(cfg.hidden)],
    ["Epochs", String(cfg.epochs)],
    ["Batch size", String(cfg.batch)],
    ["Optimizer", `Adam (lr ${cfg.lr})`],
    ["Loss", "MSE (scaled closes)"],
    ["Gradient clipping", `global norm ${cfg.clipNorm}`],
    ["Scaling", "MinMax, fitted on train"],
    [
      "Train / validation / test",
      `${cfg.splitPct - valSharePct(cfg)} / ${valSharePct(cfg)} / ${100 - cfg.splitPct} chronological`,
    ],
    ["Model selection", "epoch with the lowest validation loss"],
    ["Random seed", String(cfg.seed)],
  ];
  return (
    <div className="space-y-4">
      <div className="grid gap-4 lg:grid-cols-3">
        <Card>
          <h3 className="font-semibold" style={{ color: MODEL_COLORS.srnn }}>
            {MODEL_LABELS.srnn}
          </h3>
          <p className="mt-2 text-sm leading-6" style={{ color: "var(--ink-2)" }}>
            Elman network: a single recurrent layer h<sub>t</sub> = tanh(W·x<sub>t</sub> + U·h
            <sub>t-1</sub> + b) with a linear readout from the last hidden state (PyTorch{" "}
            <code>nn.RNN</code>, default initialisation). Used as the baseline the proposed models must
            beat.
          </p>
        </Card>
        <Card>
          <h3 className="font-semibold" style={{ color: MODEL_COLORS.gru }}>
            {MODEL_LABELS.gru}
          </h3>
          <p className="mt-2 text-sm leading-6" style={{ color: "var(--ink-2)" }}>
            Gated Recurrent Unit. Update (z) and reset (r) gates control what is remembered: n =
            tanh(W<sub>n</sub>·x + U<sub>n</sub>·(r ⊙ h) + b<sub>n</sub>), h<sub>t</sub> = (1−z) ⊙ h
            <sub>t-1</sub> + z ⊙ n. Fewer parameters than LSTM with comparable accuracy.
          </p>
        </Card>
        <Card>
          <h3 className="font-semibold" style={{ color: MODEL_COLORS.lstm }}>
            {MODEL_LABELS.lstm}
          </h3>
          <p className="mt-2 text-sm leading-6" style={{ color: "var(--ink-2)" }}>
            Long Short-Term Memory. Input, forget and output gates protect the cell state (c
            <sub>t</sub> = f ⊙ c<sub>t-1</sub> + i ⊙ g), letting gradients flow across the full 60-day
            window and capturing longer dependencies than the baseline.
          </p>
        </Card>
      </div>
      <Card>
        <CardTitle>Training Configuration (identical for all models)</CardTitle>
        <div className="mt-3 grid gap-x-8 gap-y-2 text-sm sm:grid-cols-2 lg:grid-cols-3">
          {hp.map(([k, v]) => (
            <div key={k} className="flex justify-between gap-3 border-b pb-1.5" style={{ borderColor: "var(--border)" }}>
              <span style={{ color: "var(--muted)" }}>{k}</span>
              <span className="font-medium">{v}</span>
            </div>
          ))}
        </div>
        <p className="mt-3 text-xs" style={{ color: "var(--muted)" }}>
          Implemented in Python with PyTorch (ml/models.py, ml/pipeline.py). Results are precomputed and
          served as static artifacts, so the dashboard is fully reproducible.
        </p>
      </Card>
    </div>
  );
}

/* ------------------------------ Predictions ----------------------------- */

export function PredictionsTab({ data, models = ALL_MODELS }: { data: StockArtifact; models?: ModelKey[] }) {
  return (
    <div className="space-y-4">
      <FutureChart data={data} height="h-96" models={models} />
      <TrackingCard key={data.symbol} symbol={data.symbol} models={models} />
      <Card>
        <CardTitle>{data.config.horizon} Days Prediction Table (Full)</CardTitle>
        <div className="mt-3">
          <PredictionTable data={data} models={models} />
        </div>
      </Card>
    </div>
  );
}

/* -------------------------------- Results ------------------------------- */

export function ResultsTab({
  data,
  index,
  models = ALL_MODELS,
}: {
  data: StockArtifact;
  index: DatasetIndex | null;
  models?: ModelKey[];
}) {
  return (
    <div className="space-y-4">
      <MetricsTableCard
        metrics={data.metrics}
        baseline={data.persistence}
        testPeriod={`${data.split.testStart} → ${data.split.testEnd} (${data.split.testRecords} trading days)`}
      />
      <MetricsComparisonChart data={data} />
      {data.metricsPriceOnly && (
        <Card>
          <CardTitle>Does the Earnings-Call Tone Help? (ablation, R² on test set)</CardTitle>
          <p className="mt-1 text-sm" style={{ color: "var(--muted)" }}>
            Same models, same split and hyperparameters — only the input differs. Positive Δ means the transcript
            feature improved the test fit.
          </p>
          <div className="mt-3 overflow-x-auto">
            <table className="w-full min-w-[520px] text-sm">
              <thead>
                <tr style={{ color: "var(--muted)" }}>
                  {["Model", "Price only", "Price + transcript", "Δ R²"].map((h) => (
                    <th key={h} className="px-2 py-2 text-left font-medium first:pl-0">
                      {h}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {(["srnn", "gru", "lstm"] as const).map((k) => {
                  const withT = data.metrics[k].r2;
                  const onlyP = data.metricsPriceOnly![k].r2;
                  const delta = withT - onlyP;
                  return (
                    <tr key={k} className="border-t" style={{ borderColor: "var(--border)" }}>
                      <td className="px-2 py-2.5 pl-0 font-semibold" style={{ color: MODEL_COLORS[k] }}>
                        {MODEL_LABELS[k]}
                      </td>
                      <td className="px-2 py-2.5 tabular-nums">{onlyP.toFixed(3)}</td>
                      <td className="px-2 py-2.5 tabular-nums">{withT.toFixed(3)}</td>
                      <td className="px-2 py-2.5 tabular-nums" style={{ color: delta >= 0 ? "#059669" : "#dc2626" }}>
                        {delta >= 0 ? "+" : ""}
                        {delta.toFixed(3)}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </Card>
      )}
      <TestSetChart data={data} models={models} />
      {index && (
        <Card>
          <CardTitle>Best Model per Stock (R²)</CardTitle>
          <p className="mt-1 text-xs" style={{ color: "var(--muted)" }}>
            Bold = best neural network for the stock. The persistence baseline is shown for reference, scored on the
            same test period as the models.
          </p>
          <div className="mt-3 overflow-x-auto">
            <table className="w-full min-w-[600px] text-sm">
              <thead>
                <tr style={{ color: "var(--muted)" }}>
                  {["Symbol", MODEL_LABELS.srnn, MODEL_LABELS.gru, MODEL_LABELS.lstm].map((h) => (
                    <th key={h} className="px-2 py-2 text-left font-medium first:pl-0">
                      {h}
                    </th>
                  ))}
                  <th
                    className="px-3 py-2 text-left font-medium"
                    style={{ color: BASELINE_COLOR, borderLeft: "2px dashed var(--border)", background: "#f9fafb" }}
                  >
                    {BASELINE_LABEL}
                    <span className="block text-xs font-normal">{BASELINE_SUB}</span>
                  </th>
                </tr>
              </thead>
              <tbody>
                {index.stocks.map((s) => (
                  <tr key={s.symbol} className="border-t" style={{ borderColor: "var(--border)" }}>
                    <td className="px-2 py-2.5 pl-0 font-semibold">{s.symbol}</td>
                    {(["srnn", "gru", "lstm"] as const).map((k) => (
                      <td
                        key={k}
                        className="px-2 py-2.5 tabular-nums"
                        style={{ color: MODEL_COLORS[k], fontWeight: s.metrics[k].r2 >= Math.max(s.metrics.srnn.r2, s.metrics.gru.r2, s.metrics.lstm.r2) ? 700 : 400 }}
                      >
                        {s.metrics[k].r2.toFixed(3)}
                      </td>
                    ))}
                    <td
                      className="px-3 py-2.5 tabular-nums"
                      style={{ color: BASELINE_COLOR, borderLeft: "2px dashed var(--border)", background: "#f9fafb" }}
                    >
                      {s.persistence ? s.persistence.r2.toFixed(3) : "—"}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>
      )}
    </div>
  );
}

/* --------------------------------- About -------------------------------- */

export function AboutTab() {
  return (
    <div className="space-y-4">
      <Card>
        <CardTitle>About This Project</CardTitle>
        <div className="mt-3 space-y-3 text-sm leading-6" style={{ color: "var(--ink-2)" }}>
          <p>
            This dashboard is the practical part of a thesis comparing stock-price prediction models: a
            <strong> Simple Recurrent Neural Network (SRNN)</strong> as the baseline against two proposed
            architectures, <strong>GRU</strong> and <strong>LSTM</strong>. Each model is trained on 10
            years of daily closes for four stocks (AAPL, MSFT, NVDA, TSLA), selected for high intraday
            volatility and strong long-run price fluctuations. The primary models also receive an
            earnings-call tone score derived from each quarter&apos;s call transcript.
          </p>
          <p>
            Pipeline: fetch 10 years of daily data and earnings-call transcripts → score each call&apos;s tone →
            chronological train / validation / test split (≈72 / 8 / 20; the test segment is never used
            for training or model selection) → MinMax scaling fitted on the training segment only → train
            each model with a sliding 60-day input window (identical hyperparameters), keeping the epoch
            with the lowest validation loss, once on price only and once on price + tone → evaluate one-step-ahead predictions on the test segment (RMSE, MAE, MAPE,
            R²) → generate the 60-trading-day forecast iteratively.
          </p>
          <p>
            Training runs offline via <code>npm run train</code> (ml/run.py — Python with PyTorch); the
            dashboard serves the resulting artifacts, so every number shown is reproducible.
          </p>
          <p>
            Tech stack: Next.js (App Router), React, Tailwind CSS and Recharts for the dashboard; Python with
            PyTorch for training. Earnings-call information enters the models only as the transcript tone score;
            no audio is processed. The live price on the Data Info tab comes from Yahoo Finance.
          </p>
        </div>
      </Card>
      <div
        className="flex items-start gap-3 rounded-xl p-4 text-sm"
        style={{ background: "var(--primary-soft)", border: "1px solid var(--border)" }}
      >
        <span aria-hidden style={{ color: "var(--primary)" }}>
          <InfoIcon size={20} />
        </span>
        <p>
          <strong>Note:</strong> Past performance is not indicative of future results. All projections
          are statistical estimates produced for educational/thesis purposes only — not financial advice.
        </p>
      </div>
    </div>
  );
}
