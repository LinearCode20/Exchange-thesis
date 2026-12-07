# Stock Price Prediction Dashboard (Thesis)

Compares three recurrent models for next-day stock prices on 10 years of daily data for four stocks
(AAPL, MSFT, NVDA, TSLA):

- **SRNN** (simple RNN): the baseline
- **GRU** and **LSTM**: the proposed models

Each model is trained on the first 80% of the days and tested on the last 20%, in time order. Each
model is run with two input sets:

1. **Historical price only**
2. **Historical price + earnings-call tone** (from Loughran–McDonald sentiment of each call transcript)

The models are trained in **Python (PyTorch)**. The dashboard is **Next.js + React + Recharts**.

**Not financial advice.** Thesis and educational use only.

---

## Quick start

```bash
npm install
npm run dev          # http://localhost:3000
```

The trained results are committed in `data/results/`, so the dashboard runs with no key and no Python.

## What the dashboard shows

- **Stock, input features and model** selectors.
- **Ten-year price history**, with the start of the testing period marked.
- **Testing period (last 20%)**: actual closes against each model's predictions.
- **Model performance**: RMSE, MAE, MAPE and R² on the test period, and a comparison of the two input sets.
- **Predicted vs actual for every test day**, with each model's error in %.
- **Earnings calls**: the real report dates, the sentiment counts, and the tone the model used.

## Method

### Data

| Data | Source | Notes |
| --- | --- | --- |
| Daily closes and volume, 10 years | Yahoo Finance chart API | `ml/data.py` |
| Earnings-call transcripts | Alpha Vantage `EARNINGS_CALL_TRANSCRIPT` | one per fiscal quarter; cached in `data/transcripts/` (raw files are git-ignored) |
| Real report dates | Alpha Vantage `EARNINGS` | `data/earnings/`; fetched by `scripts/fetch-earnings-dates.mjs` |
| Financial sentiment dictionary | Loughran & McDonald (2011) master dictionary | `data/dictionaries/lm-words.json` |

Fiscal quarters: Alpha Vantage labels transcripts by fiscal year, so NVDA `2024Q1` is the quarter ending
April 2023. Fiscal year-ends are AAPL September, MSFT June, NVDA January and TSLA December
(`scripts/lib/fiscal.mjs`).

### Earnings-call tone

1. **Raw tone** counts the LM positive and negative words in the transcript:
   `(positive − negative) / (positive + negative)`, in [−1, +1].
2. **Call date** is the real report date. No estimate is used.
3. **Relative tone** compares each call with the company's **earlier** calls only: a z-score over an
   expanding window, starting after 4 calls. Management speech is usually upbeat, so raw tone is nearly
   always positive. The z-score keeps only what is unusual for that company. It is clipped at ±3σ and
   scaled to [−1, +1]. This is the value the model reads; it is 0 for the first four calls.
4. **Daily signal.** A call with report date D applies from the trading day **after** D onward, until the
   next call. Nothing is used before the market could see the results.

### Models and split

- **Split:** chronological. The first 80% of trading days are training, the last 20% are testing.
  There is no validation split and no model selection: the model after the last epoch is used.
- **Scaling:** MinMax, fitted on the training segment only.
- **Input:** the 60 trading days before each day. Price-only uses 1 value per day (scaled close);
  price + tone uses 2 values per day (scaled close and tone).
- **Prediction:** each testing day is predicted from the 60 real days before it (one-step-ahead).
  Nothing is forecast beyond the data.
- **Training:** Adam (lr 0.001), batch 32, 20 epochs, 32 hidden units, gradient-norm clip 1.0, MSE loss,
  fixed seeds. Every model gets the same budget.
- **Metrics:** RMSE, MAE and MAPE in dollars or %, and R², on the test period.

### Results

Test period (last 20%, 503 trading days). R² (higher is better):

| Stock | Feature set | SRNN | GRU | LSTM |
| --- | --- | --- | --- | --- |
| AAPL | price only | 0.908 | 0.907 | **0.970** |
| AAPL | price + tone | 0.850 | **0.912** | 0.967 |
| MSFT | price only | **0.937** | 0.925 | 0.916 |
| MSFT | price + tone | **0.923** | 0.924 | 0.903 |
| NVDA | price only | **0.890** | 0.914 | 0.767 |
| NVDA | price + tone | 0.819 | **0.860** | 0.718 |
| TSLA | price only | 0.915 | 0.916 | 0.895 |
| TSLA | price + tone | 0.918 | **0.921** | 0.880 |

**How to read these:**

- The models predict the price level well on the test period (R² mostly 0.85–0.97). A high R² is
  partly expected, because prices move slowly from one day to the next.
- Adding the transcript tone does **not** help consistently. It helps GRU on AAPL and TSLA and SRNN
  on TSLA, and it hurts most other combinations, especially NVDA.
- Results come from one seed per model. Differences of about 0.01 are within seed-to-seed noise.
- LSTM is unstable on NVDA (R² 0.72–0.77).
- No direction (up or down) accuracy is reported, and the models are not evaluated for trading.

## Commands

| Command | What it does | Needs |
| --- | --- | --- |
| `npm run dev` | Starts the dashboard | — |
| `npm run build` | Production build | — |
| `npm run lint` | ESLint | — |
| `npm run fetch-transcripts` | Downloads transcripts from Alpha Vantage (resumable; stops at the free daily quota of 25 requests) | `ALPHAVANTAGE_API_KEY` in `.env.local` |
| `node scripts/fetch-earnings-dates.mjs` | Downloads the real report dates (one request per stock) | `ALPHAVANTAGE_API_KEY` |
| `npm run build-tone` | Scores transcripts and writes the tone per call, with coverage | cached transcripts and report dates |
| `npm run train` | Runs `build-tone`, then trains all four stocks in Python (about 10–15 min) | Python 3 with PyTorch, Yahoo access |
| `npm run test:ml` | Runs the Python unit tests | Python 3 with PyTorch |

Install the Python packages once: `python -m pip install -r ml/requirements.txt`.
`scripts/py.mjs` runs Python from `.venv` if one exists, otherwise from `python3` or `python`.

Before `npm run train`, commit the current `data/results/`, because it is overwritten.

## Deploying to Vercel

Vercel builds the Next.js app and serves the committed results. No key is needed on Vercel, and the
Python training is not run there (it has a time limit and a read-only filesystem). Retrain locally,
commit `data/results/` and `data/transcripts/*.tone.json`, then deploy.

`.vercelignore` leaves out the raw transcripts and the Python cache.

## Environment

| Variable | Used by | Where |
| --- | --- | --- |
| `ALPHAVANTAGE_API_KEY` | `fetch-transcripts.mjs`, `fetch-earnings-dates.mjs` | `.env.local` on your machine (git-ignored). Never sent to the browser. |

`.env.example` lists the variable. Yahoo needs no key.

## Project structure

```
ml/                           Python training (PyTorch)
  config.py                   settings: window, hidden, epochs, batch, lr, split, seed; feature sets
  data.py                     Yahoo download, tone-per-day, feature matrix
  models.py                   SRNN / GRU / LSTM
  pipeline.py                 80/20 split, scaling, training, test predictions, metrics, artifact
  metrics.py                  RMSE, MAE, MAPE, R²
  run.py                      CLI: python ml/run.py [--stock] [--features] [--epochs] [--out-dir]
  test_pipeline.py            unit tests (tone timing, split, no future values, shapes, metrics)
  requirements.txt            torch, numpy, requests
scripts/
  build-tone.mjs              transcripts → tone per call (LM dictionary, relative z-score, report dates)
  fetch-transcripts.mjs       Alpha Vantage transcripts (resumable)
  fetch-earnings-dates.mjs    Alpha Vantage report dates
  py.mjs                      runs Python (venv-aware)
  lib/tone.mjs                Loughran–McDonald tone scorer
  lib/fiscal.mjs              fiscal quarter ends
data/
  results/                    dashboard data (one JSON per stock, committed)
  transcripts/<SYMBOL>.tone.json   tone per call (committed); raw transcripts are git-ignored
  earnings/<SYMBOL>.json      real report dates (committed)
  dictionaries/lm-words.json  Loughran–McDonald positive / negative / uncertainty words
app/
  page.tsx                    selectors and layout
  api/predict/route.ts        serves a stock's results
components/dashboard/
  StockView.tsx               loads one stock and lays out the sections
  PriceHistoryChart.tsx       ten-year history with the test-period marker
  TestChart.tsx               actual vs predicted on the test period
  MetricsTables.tsx           metrics and the price vs price+tone comparison
  PredictionTable.tsx         every test day: actual, predictions, errors
  CallsTable.tsx              earnings calls and their tone
  ui.tsx                      shared card, colours, formatters
lib/types.ts                  types of the results file
```

## Dictionary source and citation

The LM word lists are taken from `LM.csv` in the `pysentiment2` package (version 0.1.1), which contains the
Loughran–McDonald master dictionary. Only the positive, negative and uncertainty flags are kept, as
`data/dictionaries/lm-words.json`.

Loughran, T. and McDonald, B. (2011). *When Is a Liability Not a Liability? Textual Analysis, Dictionaries,
and 10-Ks.* Journal of Finance, 66(1), 35–65.

## Limitations

- **Tone is a word count.** It is not an NLP model, and it reads only the words in the dictionary.
  Audio is not processed. Transcripts come as text from Alpha Vantage.
- **Relative tone needs history.** The first four calls per stock have tone 0.
- **Single seed.** Model differences of about 0.01 are not statistically established.
- **Free data limits.** Alpha Vantage gives 25 requests per day, so fetching the history takes several
  days. Calls that have not been published yet are skipped until they are.
- **Holidays and history.** The tone uses report dates from Alpha Vantage. The price history comes from
  Yahoo Finance's 10-year window.
- **Access control is not implemented.** The earlier idea of free (25 transcripts) and paid tiers needs
  user accounts and a database, which the project does not have.

## Removed in the rewrite

- The 60-day future forecast, its chart and its table.
- The predicted-vs-actual tracking (`ml/track.py`, `data/tracking/`, its API route and card).
- The persistence baseline ("tomorrow = today") everywhere.
- The validation split (replaced by the 80/20 split).
- The keyword-based sentiment, the headline sentiment card and the news/video lookups.
- The live quote (`/api/quote`) and its Yahoo helpers.
- The `dataset-index` route and `_index.json`.
- The legacy `backend/` FastAPI service and the JavaScript trainer scripts (`train-models.mjs`,
  `train-all.mjs`, `check-gradients.mjs`, `build-index.mjs`).
- The earlier JavaScript results and the comparison files.

Everything removed is still in the git history.

---

## Appendix: the `.next/` folder

`.next/` is the Next.js build output. It is git-ignored and safe to delete. Next.js rebuilds it on the next
`npm run dev` or `npm run build`. If the dashboard shows stale pages or manifest errors, stop the dev
server and run:

```powershell
Remove-Item -Recurse -Force .next
npm run dev
```
