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
- **Training:** Python (`ml/`) with PyTorch. Chronological split 72 / 8 / 20 (train / validation /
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
| `npm run track` | Runs `ml/track.py`: saves the latest forecast as a snapshot and fills in actual prices as they become known | Yahoo access |

Install the Python dependencies once, into a project virtual environment (`.venv/`, git-ignored):

```bash
python3 -m venv .venv
.venv/bin/pip install -r ml/requirements.txt      # Windows: .venv\Scripts\pip install -r ml/requirements.txt
```

The Python npm scripts (`train`, `track`, `test:ml`) run through `scripts/py.mjs`, which uses
`.venv` when it exists and falls back to `python3` / `python` otherwise.

Before `npm run train`, commit the current `data/results/` (it is overwritten). Train only when the
transcript coverage is high, because a quarter without a transcript counts as a neutral tone.

## Architecture

```
Next.js dashboard (app/, components/)
   │  /api/predict, /api/dataset-index       ← committed Python results (data/results/)
   │  /api/tracking                           ← committed predicted-vs-actual snapshots (data/tracking/)
   │  /api/quote                               ← live Yahoo price (Data Info tab)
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

- **Split (chronological):** 80% train segment / 20% test. The last 10% of the train segment is held
  out as validation, so the effective split is train 72%, validation 8%, test 20%.
  The test segment is never used for training or model selection.
- **Scaling:** MinMax fitted on the train segment only.
- **Window:** 60 trading days → next day's close.
- **Training:** Adam (lr 0.001), batch 32, up to 20 epochs, 32 hidden units, gradient-norm clip 1.0,
  MSE loss, fixed seeds. The epoch with the lowest validation loss is kept.
- **Evaluation:** RMSE, MAE, MAPE (%) and R² on the test segment, in real prices.
- **Forecast:** 60 trading days, generated iteratively. Each predicted close is appended to the window.
  Only values known on the prediction date are used.
- **Baseline:** the persistence baseline (PERSIST, "tomorrow = today") is reported next to the models.
  See [Persistence baseline](#persistence-baseline).

The leakage rules are checked by unit tests (`npm run test:ml`): the tone only applies after its call,
the scaler ignores future prices, and a window never contains its own target day.

## Results

### Primary: Python models, price + tone (test set, R²)

Results generated 2026-12-03 (PyTorch 2.8.0, seed 42). Data: 2016-12-05 → 2026-12-02
(2,512 trading days; test segment: 2024-11-29 → 2026-12-02, 503 days, identical for every model).

| Stock | SRNN | GRU | LSTM | PERSIST |
| --- | --- | --- | --- | --- |
| AAPL | 0.738 | 0.781 | 0.561 | 0.990 |
| MSFT | 0.877 | 0.861 | 0.774 | 0.976 |
| NVDA | 0.221 | 0.756 | −0.134 | 0.979 |
| TSLA | 0.880 | 0.910 | 0.837 | 0.951 |

Ablation (same models, price only): AAPL 0.706 / 0.801 / 0.858, MSFT 0.880 / 0.896 / 0.920,
NVDA 0.470 / 0.713 / 0.693, TSLA 0.892 / 0.915 / 0.872 (SRNN / GRU / LSTM).

### Persistence baseline

The **persistence baseline** ("tomorrow = today") predicts each test day's close as the previous day's
actual close. It has no parameters and is not trained; it is the simplest possible forecast, and a
model is only useful if it beats it. It is computed in `ml/metrics.py` (`persistence`) on **exactly the
same test segment** (2024-11-29 → 2026-12-02, 503 days) and with the same metric function as SRNN,
GRU and LSTM, and stored as `persistence` in `data/results/<SYMBOL>.json` and `_index.json`.

| Stock | RMSE | MAE | MAPE (%) | R² | GRU RMSE (for comparison) | GRU MAPE (%) |
| --- | --- | --- | --- | --- | --- | --- |
| AAPL | 4.53 | 3.14 | 1.22 | 0.990 | 20.88 | 5.41 |
| MSFT | 8.09 | 5.54 | 1.24 | 0.976 | 19.54 | 3.37 |
| NVDA | 4.99 | 3.57 | 2.14 | 0.979 | 17.17 | 7.49 |
| TSLA | 12.61 | 9.59 | 2.64 | 0.951 | 17.13 | 3.61 |

The baseline beats every neural network on every metric and every stock. The dashboard shows it in the
**Results** tab as a separate, grey, hatched entry labelled *Persistence Baseline (Tomorrow = Today)*:
a reference row in the metrics table, a separate bar in the comparison chart and a separate column in
the per-stock table. It is not one of the neural networks, so it is not in the model selector and is
never marked as the "best model".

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

## Dashboard features

- **Selectors (header):** stock, model (*All models* to compare, or SRNN / GRU / LSTM on its own) and
  history period (10 / 5 / 3 / 1 years; 10 years is the maximum). The model selector filters every chart
  and prediction table; the metrics tables always list all three models so they can be compared.
- **Overview:** price history plus the 60-day forecast, the forecast on its own, metrics and a sample of
  the prediction table.
- **Predictions:** full 60-day table and the predicted-vs-actual tracker (below).
- **Results:** metrics table and comparison bar chart (R², RMSE, MAE, MAPE) for SRNN, GRU, LSTM and,
  kept visually separate, the persistence baseline; the tone ablation; the one-step-ahead test-set
  chart; and R² per stock including the baseline. All on the same test period.

## Predicted vs actual (tracking)

- Each training run's 60-day forecast is saved as a **snapshot** in `data/tracking/<SYMBOL>.json`, keyed
  by the last date of the training data. Retraining on the same data replaces that snapshot; snapshots
  for earlier dates are kept, so older forecasts can still be checked.
- Forecast dates are real **US market trading days**: weekends and NYSE holidays are skipped
  (`ml/market_calendar.py`; checked against 10 years of Yahoo trading dates). One-off closures, such as
  national days of mourning, cannot be known in advance.
- `npm run track` (`ml/track.py`) fetches the real closes from Yahoo and fills in the actual price for every
  forecast day that has closed. It stores the error (predicted − actual) in $ and %. A close only counts
  after 16:30 New York time, so a live intraday price is never stored as the actual. Actual prices that
  were stored earlier are kept when they fall outside Yahoo's 6-month range.
- **Automatic updates:** the GitHub Action `.github/workflows/track.yml` runs `track.py` every weekday
  at 21:30 UTC (after the US close) and commits `data/tracking/` only when something changed. The push
  makes Vercel redeploy, so the dashboard updates without a manual step. It needs *Read and write*
  workflow permissions (Settings → Actions → General) and must be allowed to push to the default branch.
  It can also be started by hand with *Run workflow*.
- **Predictions tab:** for the chosen forecast (latest by default, older ones in a dropdown) it shows
  MAE and MAPE so far per model, a chart of the actual price against each selected model, and a table of
  all 60 days with predicted price, actual price (or **Pending**) and the error in $ and %.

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

## Project structure

```
.github/workflows/track.yml daily job: fills in actual prices, commits data/tracking/
ml/                         Python pipeline (PyTorch)
  config.py                 settings (window, horizon, hidden, epochs, split, seeds)
  data.py                   Yahoo download, tone features, chronological helpers
  models.py                 SRNN / GRU / LSTM
  pipeline.py               split → scale → train (validation) → test → 60-day forecast → artifact
  metrics.py                RMSE, MAE, MAPE, R², persistence baseline
  run.py                    CLI: python ml/run.py [--stock] [--features] [--epochs] [--val-pct]
  track.py                  predicted-vs-actual snapshots
  market_calendar.py        US market trading days and NYSE holidays (forecast dates)
  test_pipeline.py          unit tests
  requirements.txt          Python packages
scripts/                    transcript and tone pipeline (Node.js)
  fetch-transcripts.mjs     Alpha Vantage transcripts (resumable)
  build-tone.mjs            transcripts → tone per call, with coverage
  py.mjs                    runs Python from .venv (fallback python3/python) for npm scripts
  lib/fiscal.mjs            fiscal year-ends and call-date estimates
  lib/tone.mjs              word-list tone scorer
data/
  results/                  dashboard data (Python, committed)
  results-js-archive/       earlier JavaScript results (archive: README evidence, not loaded by the app)
  results-python-nodval-comparison/   protocol-matched Python run (archive: README evidence, not loaded by the app)
  tracking/                 predicted-vs-actual snapshots (committed)
  transcripts/
    <SYMBOL>.tone.json      tone per call (committed)
    <SYMBOL>/               raw transcripts (git-ignored)
app/
  page.tsx                  dashboard shell
  api/predict, api/dataset-index, api/tracking, api/quote
components/dashboard/
  tabs.tsx                  Data Info, Models, Predictions, Results, About
  TrackingCard.tsx          predicted vs actual card (Predictions tab)
  charts.tsx, KpiRow.tsx, DataSummaryCard.tsx, tables.tsx, Sidebar.tsx, ui.tsx, icons.tsx
lib/
  types.ts, yahoo.ts
```

## Removed in the Python migration

- `backend/` (the legacy FastAPI service) — no code referenced it.
- `scripts/train-models.mjs`, `scripts/train-all.mjs`, `scripts/check-gradients.mjs`,
  `scripts/build-index.mjs` (the JavaScript trainer and its helpers).
- Six unreferenced snapshot JSON files at the project root.
- `FMP_API_KEY` from `.env.example`.

Later cleanup (unused by the app, confirmed by searching all references):

- The five Next.js starter images in `public/` (`file.svg`, `globe.svg`, `next.svg`, `vercel.svg`,
  `window.svg`).
- From `lib/yahoo.ts`: `fetchQuoteSummary`, the cookie/crumb login and cache it needed, and
  `isoDateFromTimestamp`. Only `fetchChart` and `fetchSearch` are used.
- `pandas` from `ml/requirements.txt` (never imported).
- The headline "audio" display: the "Data & Audio Summary" card and the "Audio Files" box showed the
  number of Yahoo news headlines as "audio files", an estimated duration (2 hours per headline) and a
  keyword sentiment of those headlines. None of it was a model input and no audio was processed, so it
  was removed together with `/api/earnings`, `lib/sentiment.ts` and `fetchSearch`. The overview now
  shows only model inputs: daily prices and the earnings-call transcripts with their tone.

The two archive folders in `data/` are kept on purpose (see [Results](#results)).

Everything removed is still in the git history.

## Limitations and known issues

- **Call dates are estimated** (+45 days). Real `reportedDate` values exist in the `EARNINGS` endpoint.
- **Tone is a word count**, not an NLP model, and most values are positive (per-stock means 0.39–0.75).
  No audio is processed.
- **Single seed.** The ablation differences need multiple seeds before any claim is made.
- **Python results are weaker and less stable than the earlier JavaScript results.** The dashboard now
  shows the Python results. To show the JavaScript ones again, copy `data/results-js-archive/*` back to
  `data/results/`.
- **Predicted vs actual updates once a day** through the GitHub Action (a commit and a redeploy), because
  Vercel cannot write files at run time. Prices are not live during the trading day.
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
