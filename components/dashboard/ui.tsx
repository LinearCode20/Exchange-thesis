import type { ReactNode } from "react";
import type { ModelKey } from "@/lib/types";

/** White panel with a title, optional subtitle and optional right-side action. */
export function Card({
  title,
  subtitle,
  action,
  children,
  className = "",
}: {
  title?: string;
  subtitle?: ReactNode;
  action?: ReactNode;
  children: ReactNode;
  className?: string;
}) {
  return (
    <section
      className={`rounded-2xl p-5 shadow-[0_1px_2px_rgba(16,24,40,0.04),0_1px_3px_rgba(16,24,40,0.06)] sm:p-6 ${className}`}
      style={{ background: "var(--surface)", border: "1px solid var(--border)" }}
    >
      {(title || action) && (
        <div className="mb-4 flex flex-wrap items-start justify-between gap-3">
          <div>
            {title && <h2 className="text-base font-semibold" style={{ color: "var(--ink)" }}>{title}</h2>}
            {subtitle && <p className="mt-1 text-sm" style={{ color: "var(--muted)" }}>{subtitle}</p>}
          </div>
          {action}
        </div>
      )}
      {children}
    </section>
  );
}

/** Small stat tile for the summary row. */
export function Kpi({
  label,
  value,
  hint,
  accent,
}: {
  label: string;
  value: ReactNode;
  hint?: ReactNode;
  accent?: string;
}) {
  return (
    <div
      className="rounded-2xl p-4"
      style={{ background: "var(--surface)", border: "1px solid var(--border)", borderLeft: `4px solid ${accent ?? "var(--primary)"}` }}
    >
      <p className="text-xs font-medium uppercase tracking-wide" style={{ color: "var(--muted)" }}>{label}</p>
      <p className="mt-1 text-xl font-semibold tabular-nums" style={{ color: "var(--ink)" }}>{value}</p>
      {hint && <p className="mt-0.5 text-xs" style={{ color: "var(--muted)" }}>{hint}</p>}
    </div>
  );
}

/** Pill-style single choice control. */
export function Segmented<T extends string>({
  options,
  value,
  onChange,
  label,
}: {
  options: { value: T; label: string; color?: string }[];
  value: T;
  onChange: (v: T) => void;
  label: string;
}) {
  return (
    <div role="radiogroup" aria-label={label} className="inline-flex flex-wrap gap-1 rounded-xl p-1" style={{ background: "var(--wash)", border: "1px solid var(--border)" }}>
      {options.map((o) => {
        const active = o.value === value;
        return (
          <button
            key={o.value}
            type="button"
            role="radio"
            aria-checked={active}
            onClick={() => onChange(o.value)}
            className="flex items-center gap-2 rounded-lg px-3 py-1.5 text-sm font-medium transition-colors"
            style={{
              background: active ? "var(--surface)" : "transparent",
              color: active ? "var(--ink)" : "var(--muted)",
              boxShadow: active ? "0 1px 2px rgba(16,24,40,0.08)" : "none",
            }}
          >
            {o.color && <span className="h-2 w-2 rounded-full" style={{ background: o.color }} />}
            {o.label}
          </button>
        );
      })}
    </div>
  );
}

/** Coloured tag, used for errors and deltas. */
export function Badge({ children, tone }: { children: ReactNode; tone: "good" | "bad" | "neutral" }) {
  const palette = {
    good: { bg: "#ecfdf5", fg: "#047857" },
    bad: { bg: "#fef2f2", fg: "#b91c1c" },
    neutral: { bg: "var(--wash)", fg: "var(--ink-2)" },
  }[tone];
  return (
    <span className="inline-block rounded-md px-1.5 py-0.5 text-xs font-medium tabular-nums" style={{ background: palette.bg, color: palette.fg }}>
      {children}
    </span>
  );
}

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

export const fmtShortDate = (iso: string) =>
  new Date(`${iso}T00:00:00Z`).toLocaleDateString("en-US", { day: "numeric", month: "short", timeZone: "UTC" });

export const fmtPct = (v: number, digits = 2) => `${v >= 0 ? "+" : ""}${v.toFixed(digits)}%`;
