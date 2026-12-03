import type { StockArtifact } from "@/lib/types";
import { Card, CardTitle, fmtDate, fmtInt } from "./ui";
import { DatabaseIcon, FileIcon, NetworkIcon } from "./icons";

const signed = (v: number) => `${v >= 0 ? "+" : "−"}${Math.abs(v).toFixed(2)}`;

/**
 * Overview card: the model inputs only — daily prices and the earnings-call
 * transcript tone. Every value comes from the trained results file.
 */
export default function DataSummaryCard({ data }: { data: StockArtifact }) {
  const calls = data.transcriptCalls ?? [];
  const usesTone = data.features === "price+transcript" && calls.length > 0;
  const avgTone = calls.length ? calls.reduce((s, c) => s + c.tone, 0) / calls.length : null;
  const latest = calls[calls.length - 1];

  const rows: { Icon: (p: { size?: number }) => React.ReactElement; color: string; label: string; value: string }[] = [
    {
      Icon: DatabaseIcon,
      color: "#2563eb",
      label: "Daily Stock Data",
      value: `${fmtInt(data.records)} trading days (${data.dataPeriod.start} → ${data.dataPeriod.end})`,
    },
    {
      Icon: FileIcon,
      color: "#059669",
      label: "Earnings-Call Transcripts",
      value: calls.length
        ? `${calls.length} calls (${calls[0].callDate.slice(0, 4)} → ${latest.callDate.slice(0, 4)})`
        : "None loaded (tone = 0)",
    },
    {
      Icon: FileIcon,
      color: "#059669",
      label: "Transcript Tone (−1 to +1)",
      value:
        avgTone != null && latest
          ? `Average ${signed(avgTone)} · latest ${signed(latest.tone)} (${fmtDate(latest.callDate)})`
          : "—",
    },
    {
      Icon: NetworkIcon,
      color: "#7c3aed",
      label: "Model Inputs",
      value: usesTone ? "Close price + transcript tone" : "Close price only",
    },
  ];

  return (
    <Card>
      <CardTitle>Data Summary</CardTitle>
      <ul className="mt-4 space-y-4">
        {rows.map(({ Icon, color, label, value }) => (
          <li key={label} className="flex items-center gap-3">
            <span aria-hidden className="shrink-0" style={{ color }}>
              <Icon size={22} />
            </span>
            <span>
              <span className="block text-sm">{label}</span>
              <span className="block text-sm font-medium" style={{ color: "var(--ink-2)" }}>
                {value}
              </span>
            </span>
          </li>
        ))}
      </ul>
    </Card>
  );
}
