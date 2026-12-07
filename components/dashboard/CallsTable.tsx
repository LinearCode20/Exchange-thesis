import type { CallRecord } from "@/lib/types";
import { Badge, fmtDate } from "./ui";

/** Earnings calls used by the transcript feature: real report date, sentiment counts and the tone. */
export default function CallsTable({ calls }: { calls: CallRecord[] }) {
  return (
    <div className="max-h-[420px] overflow-auto rounded-xl" style={{ border: "1px solid var(--border)" }}>
      <table className="w-full min-w-[760px] text-sm">
        <thead className="sticky top-0 z-10 text-xs uppercase tracking-wide" style={{ background: "var(--wash)", color: "var(--muted)" }}>
          <tr>
            {["Fiscal quarter", "Reported", "Positive", "Negative", "Raw tone", "Relative (z)", "Tone used"].map((h) => (
              <th key={h} className="px-3 py-2.5 text-left font-medium">{h}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {[...calls].reverse().map((c) => (
            <tr key={`${c.year}Q${c.quarter}`} className="border-t transition-colors hover:bg-[var(--wash)]" style={{ borderColor: "var(--border)" }}>
              <td className="px-3 py-2.5 font-semibold" style={{ color: "var(--ink)" }}>{c.year} Q{c.quarter}</td>
              <td className="px-3 py-2.5 tabular-nums" style={{ color: "var(--ink-2)" }}>
                {fmtDate(c.callDate)}
                {c.reportTime && <span style={{ color: "var(--muted)" }}> · {c.reportTime}</span>}
              </td>
              <td className="px-3 py-2.5 tabular-nums">{c.positive}</td>
              <td className="px-3 py-2.5 tabular-nums">{c.negative}</td>
              <td className="px-3 py-2.5 tabular-nums">{c.toneRaw.toFixed(3)}</td>
              <td className="px-3 py-2.5 tabular-nums">{c.toneZ === null ? <span style={{ color: "var(--muted)" }}>—</span> : c.toneZ.toFixed(2)}</td>
              <td className="px-3 py-2.5">
                <Badge tone={c.tone > 0 ? "good" : c.tone < 0 ? "bad" : "neutral"}>
                  {c.tone >= 0 ? "+" : ""}{c.tone.toFixed(2)}
                </Badge>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
