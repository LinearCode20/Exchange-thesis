"use client";

import { useState } from "react";
import StockView, { type Selection } from "@/components/dashboard/StockView";
import { Section, Select } from "@/components/dashboard/ui";
import type { FeatureKey, ModelKey } from "@/lib/types";

const STOCKS = ["AAPL", "MSFT", "NVDA", "TSLA"];

export default function Page() {
  const [symbol, setSymbol] = useState("AAPL");
  const [selection, setSelection] = useState<Selection>({ feature: "price+transcript", model: "all" });

  return (
    <div className="mx-auto max-w-[1100px] px-4 py-6 sm:px-6">
      <h1 className="mb-1 text-3xl font-bold">Stock Prediction Dashboard</h1>
      <p className="mb-5" style={{ color: "var(--muted)" }}>
        SRNN (Baseline) | GRU &amp; LSTM (Proposed) — results from trained models on 10 years of prices and earnings-call transcripts
      </p>

      <Section className="mb-4">
        <div className="flex flex-wrap items-center gap-x-6 gap-y-3">
          <Select label="Stock" value={symbol} onChange={setSymbol} options={STOCKS.map((s) => ({ value: s, label: s }))} />
          <Select
            label="Model"
            value={selection.model}
            onChange={(v) => setSelection({ ...selection, model: v as ModelKey | "all" })}
            options={[
              { value: "all", label: "All models" },
              { value: "srnn", label: "SRNN" },
              { value: "gru", label: "GRU" },
              { value: "lstm", label: "LSTM" },
            ]}
          />
          <Select
            label="Input features"
            value={selection.feature}
            onChange={(v) => setSelection({ ...selection, feature: v as FeatureKey })}
            options={[
              { value: "price+transcript", label: "Historical Price + Transcript Tone" },
              { value: "price", label: "Historical Price Only" },
            ]}
          />
        </div>
      </Section>

      <StockView symbol={symbol} selection={selection} />
    </div>
  );
}
