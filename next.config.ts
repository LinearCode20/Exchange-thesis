import type { NextConfig } from "next";

// The dashboard reads precomputed results only. No external backend and no live data calls.
// API routes: app/api/predict (results written by ml/run.py, in data/results/).
const nextConfig: NextConfig = {};

export default nextConfig;
