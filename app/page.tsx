"use client";

import { useState } from "react";
import StockView, { type Selection } from "@/components/dashboard/StockView";
import { MODEL_COLORS, MODEL_KEYS, MODEL_SHORT, Segmented } from "@/components/dashboard/ui";
import type { FeatureKey, ModelKey } from "@/lib/types";

const STOCKS = ["AAPL", "MSFT", "NVDA", "TSLA"];

export default function Page() {
  const [symbol, setSymbol] = useState("AAPL");
  const [selection, setSelection] = useState<Selection>({ feature: "price+transcript", model: "all" });

  return (
    <div className="min-h-screen">
      <header className="sticky top-0 z-20 border-b backdrop-blur" style={{ background: "rgba(255,255,255,0.9)", borderColor: "var(--border)" }}>
        <div className="mx-auto flex max-w-[1200px] flex-wrap items-center justify-between gap-3 px-4 py-3 sm:px-6">
          <div className="flex items-center gap-3">
            <span className="flex h-9 w-9 items-center justify-center rounded-xl text-sm font-bold text-white" style={{ background: "var(--primary)" }}>
              SP
            </span>
            <div>
              <h1 className="text-base font-semibold leading-tight" style={{ color: "var(--ink)" }}>Stock Price Prediction</h1>
              <p className="text-xs" style={{ color: "var(--muted)" }}>SRNN vs GRU vs LSTM · 80% train · 20% test</p>
            </div>
          </div>
          <nav aria-label="Stock" className="flex gap-1 rounded-xl p-1" style={{ background: "var(--wash)", border: "1px solid var(--border)" }}>
            {STOCKS.map((s) => {
              const active = s === symbol;
              return (
                <button
                  key={s}
                  type="button"
                  aria-current={active ? "page" : undefined}
                  onClick={() => setSymbol(s)}
                  className="rounded-lg px-3 py-1.5 text-sm font-semibold transition-colors"
                  style={{
                    background: active ? "var(--primary)" : "transparent",
                    color: active ? "#ffffff" : "var(--ink-2)",
                  }}
                >
                  {s}
                </button>
              );
            })}
          </nav>
        </div>
        <div className="mx-auto flex max-w-[1200px] flex-wrap items-center gap-3 px-4 pb-3 sm:px-6">
          <Segmented<FeatureKey>
            label="Input features"
            value={selection.feature}
            onChange={(f) => setSelection({ ...selection, feature: f })}
            options={[
              { value: "price", label: "Price only" },
              { value: "price+transcript", label: "Price + transcript" },
            ]}
          />
          <Segmented<ModelKey | "all">
            label="Model"
            value={selection.model}
            onChange={(m) => setSelection({ ...selection, model: m })}
            options={[
              { value: "all", label: "All three" },
              ...MODEL_KEYS.map((m) => ({ value: m, label: MODEL_SHORT[m], color: MODEL_COLORS[m] })),
            ]}
          />
        </div>
      </header>

      <main className="mx-auto max-w-[1200px] px-4 py-6 sm:px-6">
        <StockView key={symbol} symbol={symbol} selection={selection} />
      </main>

      <footer className="mx-auto max-w-[1200px] px-4 pb-8 pt-2 text-xs sm:px-6" style={{ color: "var(--muted)" }}>
        Not financial advice. Thesis and educational use only. Models are trained in Python (PyTorch) with
        ml/run.py; the transcript tone uses the Loughran–McDonald financial sentiment dictionary.
      </footer>
    </div>
  );
}
