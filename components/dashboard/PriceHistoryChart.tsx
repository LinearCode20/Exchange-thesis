"use client";

import { Area, AreaChart, CartesianGrid, ReferenceArea, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import type { StockArtifact } from "@/lib/types";
import { fmtDate, money } from "./ui";

/** Ten years of daily closes. The shaded band is the testing period (last 20% of days). */
export default function PriceHistoryChart({ data }: { data: StockArtifact }) {
  const rows = data.history.dates.map((d, i) => ({ date: d, close: data.history.close[i] }));
  const last = data.history.dates[data.history.dates.length - 1];
  return (
    <div className="h-72">
      <ResponsiveContainer width="100%" height="100%">
        <AreaChart data={rows} margin={{ top: 12, right: 12, left: 0, bottom: 0 }}>
          <defs>
            <linearGradient id="priceFill" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor="#2563eb" stopOpacity={0.22} />
              <stop offset="100%" stopColor="#2563eb" stopOpacity={0} />
            </linearGradient>
          </defs>
          <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" vertical={false} />
          <XAxis dataKey="date" tick={{ fontSize: 11, fill: "var(--muted)" }} axisLine={false} tickLine={false} minTickGap={48} tickFormatter={(v: string) => v.slice(0, 4)} />
          <YAxis tick={{ fontSize: 11, fill: "var(--muted)" }} axisLine={false} tickLine={false} domain={["auto", "auto"]} tickFormatter={(v: number) => `$${Math.round(v)}`} width={56} />
          <Tooltip
            cursor={{ stroke: "var(--muted)", strokeDasharray: "3 3" }}
            contentStyle={{ borderRadius: 10, border: "1px solid var(--border)", fontSize: 12 }}
            labelFormatter={(v) => fmtDate(String(v))}
            formatter={(v) => [money(Number(v)), "Close"]}
          />
          <ReferenceArea x1={data.split.testStart} x2={last} fill="#2563eb" fillOpacity={0.06} ifOverflow="extendDomain" label={{ value: "Test period", position: "insideTopLeft", fontSize: 11, fill: "#2563eb" }} />
          <Area type="monotone" dataKey="close" stroke="#2563eb" strokeWidth={1.8} fill="url(#priceFill)" dot={false} isAnimationActive={false} />
        </AreaChart>
      </ResponsiveContainer>
    </div>
  );
}
