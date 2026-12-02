import { NextRequest, NextResponse } from "next/server";
import aapl from "@/data/tracking/AAPL.json";
import msft from "@/data/tracking/MSFT.json";
import nvda from "@/data/tracking/NVDA.json";
import tsla from "@/data/tracking/TSLA.json";

/**
 * Predicted vs actual tracking, written by ml/track.py. Static imports keep the
 * JSON in the serverless bundle. Note: it only changes when the file is
 * regenerated and deployed; Vercel cannot update it at runtime.
 */
const TRACKING: Record<string, unknown> = {
  AAPL: aapl,
  MSFT: msft,
  NVDA: nvda,
  TSLA: tsla,
};

export async function GET(request: NextRequest) {
  const symbol = (request.nextUrl.searchParams.get("symbol") ?? "").trim().toUpperCase();
  const tracking = TRACKING[symbol];
  if (!tracking) {
    return NextResponse.json(
      { error: `No tracking data for "${symbol || "?"}". Available: ${Object.keys(TRACKING).join(", ")}.` },
      { status: 404 },
    );
  }
  return NextResponse.json(tracking);
}
