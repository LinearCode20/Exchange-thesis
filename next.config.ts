import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  // All data comes from the built-in API routes:
  //   /api/predict       – precomputed SRNN/GRU/LSTM results + persistence baseline (data/results/, written by ml/run.py)
  //   /api/dataset-index – cross-stock dataset and metrics summary (data/results/_index.json)
  //   /api/tracking      – predicted-vs-actual snapshots (data/tracking/, written by ml/track.py)
  //   /api/quote         – live Yahoo Finance price
  //   /api/earnings      – earnings news/video headlines from Yahoo search (display only, no transcripts)
  // No external backend is required in development or production.
};

export default nextConfig;
