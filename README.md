# Stock Prediction Dashboard (Thesis)

Compares stock-price prediction models — **SRNN (baseline)** vs **GRU & LSTM (proposed)** — on 10 years
of daily prices for four stocks (AAPL, MSFT, NVDA, TSLA). The models are trained in **Python
(PyTorch)** on historical closes, with an optional **earnings-call tone** score. They predict the next
day's close and a 60-trading-day path. The dashboard is **Next.js + React + Tailwind + Recharts**.

**Not financial advice** — thesis and educational use only.

---

## Summary

- **What it shows:** 10 years of price history, model predictions (next day, and a 60-day path), a
  predicted-vs-actual tracker, metrics, and an ablation that asks whether the earnings-call tone helps.
- **Training:** Python (`ml/`) with PyTorch. Chronological split 70 / 10 / 20 (train / validation /
  test). The validation part is only used to pick the best epoch.
- **Dashboard data:** the Python results in `data/results/` (committed). The earlier JavaScript
  results are kept in `data/results-js-archive/` for comparison.
- **What the models predict:** the **price level**. They do **not** predict direction reliably
  (about 50%, see [Results](#results)).
- **Headline finding:** the Python models are **weaker** than the earlier JavaScript models and
  unstable on some stocks. The PERSIST baseline ("tomorrow = today") beats every model.
- **Not done yet:** free (25 transcripts) and paid access with usage tracking. This needs a user and
  database system that the project does not have (see [Not implemented](#not-implemented)).

---

## Quick start

```bash
npm install
npm run dev          # http://localhost:3000
```

No key is needed to run the dashboard. The trained results are committed in `data/results/`.

## Commands

| Command | What it does | Needs |
| --- | --- | --- |
| `npm run dev` | Starts the dashboard | — |
| `npm run build` | Production build | — |
| `npm run lint` | ESLint | — |
| `npm run fetch-transcripts` | Downloads earnings-call transcripts from Alpha Vantage (resumable, stops at the daily quota of 25 requests) | `ALPHAVANTAGE_API_KEY` in `.env.local` |
| `npm run build-tone` | Scores transcripts into one tone number per call and prints coverage | cached transcripts |
| `npm run train` | Runs `build-tone`, then trains all four stocks in Python (`ml/run.py`), about 15–20 min | Python 3 with PyTorch, Yahoo access |
| `npm run test:ml` | Runs the Python unit tests (leakage rules, model shapes, metrics) | Python 3 with PyTorch |
| `python ml/track.py` | Saves the latest forecast as a snapshot and fills in actual prices as they become known | Yahoo access |

Install the Python dependencies once: `python -m pip install -r ml/requirements.txt`.

Before `npm run train`, commit the current `data/results/` (it is overwritten). Train only when the
transcript coverage is high, because a quarter without a transcript counts as a neutral tone.

## Architecture

```
Next.js dashboard (app/, components/)
   │  /api/predict, /api/dataset-index       ← committed Python results (data/results/)
   │  /api/tracking                           ← committed predicted-vs-actual snapshots (data/tracking/)
   │  /api/quote, /api/earnings               ← live Yahoo calls (price, news, videos)
   ▼
Offline Python pipeline (ml/, run by hand)
   fetch-transcripts (Alpha Vantage) → build-tone (scripts/) → ml/run.py (PyTorch) → data/results/
   ml/track.py (daily) → data/tracking/
```

Python does all the model work. The Next.js app only reads files and calls Yahoo for live data.
There is no Python server: the dashboard does not depend on Python at run time.

## Data sources

| Data | Source | Code | Used for |
| --- | --- | --- | --- |
| 10 years of daily closes and volume | Yahoo chart API (`range=10y&interval=1d`) | `ml/data.py` (`fetch_ten_year_chart`) | Training, history chart |
| Earnings-call transcripts (one per fiscal quarter) | Alpha Vantage `EARNINGS_CALL_TRANSCRIPT` | `scripts/fetch-transcripts.mjs` | Tone score (raw files are cached in `data/transcripts/`, not committed) |
| Tone score per call | Word count on the transcript | `scripts/lib/tone.mjs`, `scripts/build-tone.mjs` | Model input (`data/transcripts/<SYMBOL>.tone.json`, committed) |
| Fiscal quarter ends, call-date estimates | Fiscal year-ends per company | `scripts/lib/fiscal.mjs` | Matching quarters to dates |
| Actual closes for tracking | Yahoo chart API (`range=6mo`) | `ml/track.py` | Predicted vs actual |
| Live price and % change | Yahoo chart API (`range=5d`) | `app/api/quote/route.ts` | Data Info tab |
| News and video headlines | Yahoo search API | `app/api/earnings/route.ts` | "Audio Files" card (display only) |

### How the transcript is used

1. **Download.** Each **fiscal** quarter is requested. Alpha Vantage labels quarters by fiscal year:
   NVDA `2024Q1` is the quarter ending April 2023. Fiscal year-ends: AAPL September, MSFT June,
   NVDA January, TSLA December.
2. **Score.** `tone = (positive words − negative words) / (positive + negative)`, a value from −1 to +1,
   using a compact word list written for this thesis (not the full published dictionary).
3. **Date.** Alpha Vantage does not return the call date, so it is estimated as fiscal quarter end +
   45 days. This is conservative: the model never sees a call before it could have happened. The
   `EARNINGS` endpoint does return real `reportedDate` values, but the pipeline does not use them yet.
4. **Daily signal.** The tone applies from the trading day **after** the call and stays until the next
   call. Before the first call it is 0.
5. **Model input.** Each day is `[scaled close, tone]`. The model reads 60 days of this and predicts the
   next day's close.
6. **Forecast.** During the 60-day path the tone stays at its last known value.

Each stock is trained twice: **price only** and **price + tone**. The dashboard shows the price + tone
run as the primary result, and the price-only run as the ablation.

## Models and protocol (Python, PyTorch)

| | SRNN (baseline) | GRU (proposed) | LSTM (proposed) |
| --- | --- | --- | --- |
| Implementation | `nn.RNN` (tanh) | `nn.GRU` | `nn.LSTM` |
| Head | Linear layer on the last hidden state | same | same |

**Protocol (identical for all models):**

- **Split (chronological):** train 70%, validation 10% (the last part of the train segment), test 20%.
  The test segment is never used for training or model selection.
- **Scaling:** MinMax fitted on the train segment only.
- **Window:** 60 trading days → next day's close.
- **Training:** Adam (lr 0.001), batch 32, up to 20 epochs, 32 hidden units, gradient-norm clip 1.0,
  MSE loss, fixed seeds. The epoch with the lowest validation loss is kept.
- **Evaluation:** RMSE, MAE, MAPE (%) and R² on the test segment, in real prices.
- **Forecast:** 60 trading days, generated iteratively. Each predicted close is appended to the window.
  Only values known on the prediction date are used.
- **Baseline:** PERSIST (tomorrow = today) is reported next to the models.

The leakage rules are checked by unit tests (`npm run test:ml`): the tone only applies after its call,
the scaler ignores future prices, and a window never contains its own target day.

## Results

### Primary: Python models, price + tone (test set, R²)

Data: 2016-12 → 2026-12 (test segment: 2024-11 → 2026-12, 503 days).

| Stock | SRNN | GRU | LSTM | PERSIST |
| --- | --- | --- | --- | --- |
| AAPL | 0.694 | 0.776 | 0.526 | 0.990 |
| MSFT | 0.874 | 0.880 | 0.794 | 0.976 |
| NVDA | 0.169 | 0.775 | −0.185 | 0.979 |
| TSLA | 0.896 | 0.906 | 0.871 | 0.951 |

Ablation (same models, price only): AAPL 0.749 / 0.807 / 0.871, MSFT 0.884 / 0.906 / 0.921,
NVDA 0.431 / 0.726 / 0.701, TSLA 0.880 / 0.909 / 0.880 (SRNN / GRU / LSTM).

### Earlier JavaScript models (archived in `data/results-js-archive/`, price + tone)

| Stock | SRNN | GRU | LSTM |
| --- | --- | --- | --- |
| AAPL | 0.863 | **0.973** | 0.936 |
| MSFT | 0.939 | **0.961** | 0.924 |
| NVDA | 0.856 | **0.950** | 0.920 |
| TSLA | 0.901 | **0.939** | 0.886 |

A protocol-matched Python run without validation (80% train, last epoch, same as the JavaScript
trainer) gave a mean R² of 0.909 against 0.928 for the JavaScript models on price only
(`data/results-python-nodval-comparison/`). The gap is mostly in GRU and LSTM. The likely causes are
implementation details (weight initialization and training details), which were not matched exactly.

### How to read these numbers honestly

- **PERSIST has the highest R²** on every stock. R² looks high mainly because prices change slowly,
  not because the models predict well.
- **Direction is close to a coin flip.** The models get the sign of the next day's move right about
  47–51% of the time. A rule that always says "up" gets 50–54% (the share of up days in the test set).
- **Some runs are unstable.** NVDA SRNN and LSTM are very weak with Python, and the results depend on
  the seed. Single-seed results need multiple seeds before any claim is made.
- **Tone effect is inconsistent.** In the Python ablation the tone helps some models and hurts
  others, depending on the stock. In the JavaScript run GRU improved and LSTM got worse on most stocks.
- **Event study** (reported dates from Alpha Vantage `EARNINGS`): the correlation between a call's
  tone and the next day's return is 0.16 (160 calls) and 0.07 over three days. Per stock it ranges from
  −0.13 (AAPL) to +0.24 (MSFT). This is weak and inconsistent, and it is not in the repository.

## Predicted vs actual (tracking)

- Each training run's 60-day forecast is saved once as a **snapshot** in `data/tracking/<SYMBOL>.json`,
  keyed by the last date of the training data.
- `python ml/track.py` fetches the real closes from Yahoo and fills in the actual price for every
  forecast day that has already happened. It also stores the error (predicted − actual) and the % error.
- Days without an actual price show **Pending**. The Predictions tab shows a chart and a table with
  predicted, actual and the GRU error.
- **Limitation:** on Vercel the files cannot be updated at run time. Run `track.py` locally, commit the
  updated `data/tracking/` files, and deploy.

## Not implemented

**Free (25 transcripts) and paid access with usage tracking** is not built. It needs:

- user accounts (sign-up and sign-in),
- a database that stores each user's plan and transcript usage,
- server-side checks before a transcript is returned.

The project has none of these, and a fake check in the browser would not be secure. The scope of the
25 limit is also still to be confirmed: total across all four stocks, or per stock.

## Environment

| Variable | Used by | Where |
| --- | --- | --- |
| `ALPHAVANTAGE_API_KEY` | `scripts/fetch-transcripts.mjs` only | `.env.local` on your machine. Never sent to the browser. |

- `.env.example` lists the variables the project needs (only `ALPHAVANTAGE_API_KEY`).
- `.env.local` is git-ignored. It may still contain an old `FMP_API_KEY` line from the earlier
  transcript source. Nothing reads it any more, so it can be deleted.
- Yahoo needs no key.

## Deploying to Vercel

Push to GitHub and import the repository on [vercel.com](https://vercel.com). No configuration is needed.
The API routes are serverless functions, and the committed JSON files are bundled with them. No key is
needed on Vercel. Vercel cannot run the Python training (time limit, read-only filesystem), so retrain
locally, commit the updated `data/results/` and `data/tracking/` files, and deploy.

## API routes

| Route | Purpose |
| --- | --- |
| `GET /api/predict?symbol=AAPL` | Full artifact: history, metrics, test predictions, 60-day forecast, tone calls |
| `GET /api/tracking?symbol=AAPL` | Predicted vs actual snapshots |
| `GET /api/dataset-index` | Cross-stock dataset and metrics summary |
| `GET /api/quote?symbol=AAPL` | Live price from Yahoo (Data Info tab) |
| `GET /api/earnings?symbol=AAPL` | News and video links (audio summary card) |

## Project structure

```
ml/                         Python pipeline (PyTorch)
  config.py                 settings (window, horizon, hidden, epochs, split, seeds)
  data.py                   Yahoo download, tone features, chronological helpers
  models.py                 SRNN / GRU / LSTM
  pipeline.py               split → scale → train (validation) → test → 60-day forecast → artifact
  metrics.py                RMSE, MAE, MAPE, R², persistence baseline
  run.py                    CLI: python ml/run.py [--stock] [--features] [--epochs] [--val-pct]
  track.py                  predicted-vs-actual snapshots
  test_pipeline.py          unit tests
  requirements.txt          Python packages
scripts/                    transcript and tone pipeline (Node.js)
  fetch-transcripts.mjs     Alpha Vantage transcripts (resumable)
  build-tone.mjs            transcripts → tone per call, with coverage
  lib/fiscal.mjs            fiscal year-ends and call-date estimates
  lib/tone.mjs              word-list tone scorer
data/
  results/                  dashboard data (Python, committed)
  results-js-archive/       earlier JavaScript results (comparison)
  results-python-nodval-comparison/   protocol-matched Python run (comparison)
  tracking/                 predicted-vs-actual snapshots (committed)
  transcripts/
    <SYMBOL>.tone.json      tone per call (committed)
    <SYMBOL>/               raw transcripts (git-ignored)
app/
  page.tsx                  dashboard shell
  api/predict, api/dataset-index, api/tracking, api/quote, api/earnings
components/dashboard/
  tabs.tsx                  Data Info, Models, Predictions, Results, About
  TrackingCard.tsx          predicted vs actual card (Predictions tab)
  charts.tsx, KpiRow.tsx, DataAudioCard.tsx, tables.tsx, Sidebar.tsx, ui.tsx, icons.tsx
lib/
  types.ts, yahoo.ts, sentiment.ts
```

## Removed in the Python migration

- `backend/` (the legacy FastAPI service) — no code referenced it.
- `scripts/train-models.mjs`, `scripts/train-all.mjs`, `scripts/check-gradients.mjs`,
  `scripts/build-index.mjs` (the JavaScript trainer and its helpers).
- Six unreferenced snapshot JSON files at the project root.
- `FMP_API_KEY` from `.env.example`.

Everything removed is still in the git history.

## Limitations and known issues

- **Call dates are estimated** (+45 days). Real `reportedDate` values exist in the `EARNINGS` endpoint.
- **Tone is a word count**, not an NLP model, and most values are positive (per-stock means 0.39–0.75).
  No audio is processed.
- **Single seed.** The ablation differences need multiple seeds before any claim is made.
- **Python results are weaker and less stable than the earlier JavaScript results.** The dashboard now
  shows the Python results. To show the JavaScript ones again, copy `data/results-js-archive/*` back to
  `data/results/`.
- **Predicted vs actual needs a daily run** of `ml/track.py` plus a commit, because Vercel cannot run it.
- **Free and paid access** is not implemented (see above).
- **Tables are not comparable with older versions of this README:** the data window has moved forward,
  and the Python pipeline has replaced the JavaScript one.

---

## Appendix: the `.next/` folder

`.next/` is the build output of Next.js (16.3.3 in this project). Development and production output are
kept apart:

| Path | Created by | Purpose |
| --- | --- | --- |
| `.next/dev/` | `npm run dev` | Development server output: compiled pages, hot-reload cache, dev logs |
| `.next/` (top level) | `npm run build` | Production build output |

`.next/` is git-ignored, so none of it is committed. It is safe to delete. Next.js rebuilds it on the next
`npm run dev` or `npm run build`.

Main items inside `.next/dev/`:

- `cache/` (~125 MB): persistent compile cache, the largest part. Makes restarts and hot reloads fast.
- `server/` (~29 MB): server-side compiled code (pages and API routes) and server manifests.
- `static/` (~30 MB): browser files served under `/_next/static/` (JavaScript chunks, media).
- `build/`: build internals.
- `logs/next-development.log`: dev server log, useful when something breaks.
- `trace`: compile timing trace.
- `types/`: generated TypeScript helpers (`routes.d.ts` and others).
- `*-manifest.json`: maps of routes, pages and chunks, used by the server and the browser.

**When to delete it:** if the dashboard shows stale pages or manifest errors. Stop `npm run dev`, then:

```powershell
Remove-Item -Recurse -Force .next
npm run dev
```

This does not touch code or data. The next start is just slower.
