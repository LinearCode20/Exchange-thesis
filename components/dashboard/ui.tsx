import type { ReactNode } from "react";
import type { ModelKey } from "@/lib/types";

/** Section panel (white, thin border, rounded), as in the prototype. */
export function Section({ title, children, className = "" }: { title?: string; children: ReactNode; className?: string }) {
  return (
    <section
      className={`rounded-xl p-5 sm:p-6 ${className}`}
      style={{ background: "var(--surface)", border: "1px solid var(--border)" }}
    >
      {title && <h2 className="mb-3 text-lg font-semibold">{title}</h2>}
      {children}
    </section>
  );
}

/** Summary card: bold value with a small caption underneath (the "10 Years / Historical data" cards). */
export function Tile({ value, caption }: { value: string; caption: string }) {
  return (
    <div className="min-w-[200px] flex-1 rounded-lg p-[18px]" style={{ background: "var(--surface)", border: "1px solid var(--border)" }}>
      <div className="text-xl font-bold tabular-nums">{value}</div>
      <div className="mt-1 text-sm" style={{ color: "var(--muted)" }}>{caption}</div>
    </div>
  );
}

/** Labelled select, styled like the prototype's dropdowns. */
export function Select({
  label,
  value,
  onChange,
  options,
}: {
  label: string;
  value: string;
  onChange: (v: string) => void;
  options: { value: string; label: string }[];
}) {
  return (
    <label className="flex items-center gap-2 text-sm font-medium">
      <span>{label}</span>
      <select
        value={value}
        onChange={(e) => onChange(e.target.value)}
        className="rounded-md px-3 py-2 text-sm"
        style={{ border: "1px solid var(--border-strong)", background: "var(--surface)", color: "var(--ink)" }}
      >
        {options.map((o) => (
          <option key={o.value} value={o.value}>{o.label}</option>
        ))}
      </select>
    </label>
  );
}

/** Table with the prototype's look: light header, thin row borders. */
export const TABLE_CLASS = "w-full border-collapse text-sm";
export const TH_CLASS = "border-b px-2.5 py-2.5 text-left text-sm font-semibold";
export const TD_CLASS = "border-b px-2.5 py-2.5 tabular-nums";

export const MODEL_COLORS: Record<ModelKey, string> = {
  srnn: "var(--srnn)",
  gru: "var(--gru)",
  lstm: "var(--lstm)",
};

export const MODEL_LABELS: Record<ModelKey, string> = {
  srnn: "SRNN (baseline)",
  gru: "GRU",
  lstm: "LSTM",
};

export const MODEL_SHORT: Record<ModelKey, string> = { srnn: "SRNN", gru: "GRU", lstm: "LSTM" };

export const MODEL_KEYS: ModelKey[] = ["srnn", "gru", "lstm"];

export const money = (v: number) =>
  v.toLocaleString("en-US", { style: "currency", currency: "USD", maximumFractionDigits: 2 });

export const fmtInt = (v: number) => v.toLocaleString("en-US");

export const fmtDate = (iso: string) =>
  new Date(`${iso}T00:00:00Z`).toLocaleDateString("en-US", { day: "numeric", month: "short", year: "numeric", timeZone: "UTC" });
