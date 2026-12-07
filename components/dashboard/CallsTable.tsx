import type { CallRecord } from "@/lib/types";
import { TABLE_CLASS, TD_CLASS, TH_CLASS, fmtDate } from "./ui";

/** Earnings calls used by the transcript feature: real report date, sentiment counts and the tone. */
export default function CallsTable({ calls }: { calls: CallRecord[] }) {
  return (
    <div className="max-h-[420px] overflow-auto">
      <table className={TABLE_CLASS}>
        <thead className="sticky top-0" style={{ background: "var(--surface)" }}>
          <tr>
            {["Fiscal quarter", "Reported", "Positive words", "Negative words", "Raw tone", "Relative (z)", "Tone used"].map((h) => (
              <th key={h} className={TH_CLASS}>{h}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {[...calls].reverse().map((c) => (
            <tr key={`${c.year}Q${c.quarter}`}>
              <td className={TD_CLASS} style={{ fontWeight: 600 }}>{c.year} Q{c.quarter}</td>
              <td className={TD_CLASS}>
                {fmtDate(c.callDate)}
                {c.reportTime && <span style={{ color: "var(--muted)" }}> · {c.reportTime}</span>}
              </td>
              <td className={TD_CLASS}>{c.positive}</td>
              <td className={TD_CLASS}>{c.negative}</td>
              <td className={TD_CLASS}>{c.toneRaw.toFixed(3)}</td>
              <td className={TD_CLASS}>{c.toneZ === null ? "—" : c.toneZ.toFixed(2)}</td>
              <td className={TD_CLASS} style={{ color: c.tone > 0 ? "#16a34a" : c.tone < 0 ? "#dc2626" : "var(--ink-2)", fontWeight: 600 }}>
                {c.tone >= 0 ? "+" : ""}{c.tone.toFixed(2)}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
