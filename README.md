# Stock Price Prediction Dashboard (Thesis)

Compares three recurrent models for next-day stock prices on 10 years of daily data for four stocks
(AAPL, MSFT, NVDA, TSLA):

- **SRNN** (simple RNN): the baseline
- **GRU** and **LSTM**: the proposed models

Each model is run with two input sets:

1. **Historical price only**
2. **Historical price + earnings-call tone** (Loughran–McDonald sentiment of each call transcript)

The models are trained in **Python (PyTorch)**. The dashboard is **Next.js + React + Recharts**.

---

## Quick start

```bash
npm install
npm run dev          # http://localhost:3000
```

The trained results are committed in `data/results/`, so the dashboard runs with no key and no Python.

## Protocol

### Data layout (chronological)

```
|<----------------------- first 80% ----------------------->|<- final 20% ->|
|<------ training 70% ------>|<---- validation 10% ---->|       testing        |
```

- **Training (70%)** fits the weights.
- **Validation (10%)**, the last 10% of the first 80%, chooses the best epoch and the hyperparameters
  (`ml/tune.py`).
- **Testing (final 20%)** is used once per run to report the numbers. It is never used for any choice.

Every testing day is predicted one step ahead from the 60 real trading days before it. No future value
is used, and no forecast beyond the data is made.

### Fixed study period

The study period is fixed in `data/period.json`: **2016-01-01 to 2026-01-01** (start inclusive, end exclusive).
Every script reads this one file.

- Prices are downloaded **once** for this period (`npm run download-prices`) and saved in `data/prices/`.
  Training reads those files and never calls the network, so every run uses the same numbers.
- Transcripts and tone are built only for fiscal quarters whose call falls inside the period.
- Changing the period means re-running `npm run download-prices`, `npm run build-tone` and `npm run train`.

### Earnings-call tone

1. **Raw tone** = (positive − negative) / (positive + negative), counting words in the Loughran & McDonald
   (2011) dictionary (`data/dictionaries/lm-words.json`). Management speech is generally upbeat, so raw
   tone is nearly always positive.
2. **Relative tone** = z-score of the raw tone against the company's **earlier** calls only (expanding
   window, starting after 4 calls), clipped at ±3σ and scaled to [−1, +1]. This is the value the model reads.
3. **Call date** = the real report date from Alpha Vantage's `EARNINGS` endpoint. The tone applies from the
   trading day **after** the report date until the next call.
4. Fiscal quarters are matched to report dates by fiscal year-end. `npm run verify-transcripts` checks
   every transcript: the fiscal quarter end matches an Alpha Vantage row, the report lag is 0–90 days, and
   the text names the fiscal year (2-digit forms such as "fiscal '18" included).

### Missing transcript data

Every quarter ends in one of three states:

- **valid:** the saved file contains transcript text. A saved file without text, or one that holds an API
  note, is not valid and is fetched again.
- **unavailable:** Alpha Vantage answered without transcript text. The quarter is listed in
  `data/transcripts/unavailable.json` with the reason and the attempt dates. It is asked again after 30 days,
  so a transcript published later is picked up automatically.
- **missing:** not fetched yet, or the last request failed. It is fetched on the next run.

Nothing is filled with a made-up value. The pipeline prints a warning for missing quarters, and the dashboard
shows a banner on the price + tone view. Missing quarters are also listed in `transcriptCoverage` of each
result file. A quarter without a call gets tone 0, and the banner says so.

### Models and training

- **Models:** SRNN (baseline), GRU and LSTM, implemented in PyTorch with the same hidden size, optimiser,
  batch size, epochs and gradient clipping.
- **Scaling (per input window):** for the prediction of day *i*, the 60 days before it are scaled to [0, 1] with their own min and max, and the target (close of day *i*) with the same two numbers. The prediction is converted back to a price with them. Only past data is used, so nothing leaks in, and prices that move far outside the training range remain representable.
- **Input:** 60 trading days. Price-only has 1 value per day (scaled close); price + tone has 2 (scaled close
  and tone).
- **Epochs:** the training and validation MSE are recorded after every epoch. The weights of the epoch with
  the lowest validation MSE are kept.
- **Seeds:** every model and feature set is trained with 5 seeds (42–46). Results are reported as mean ±
  standard deviation over these seeds.

### Hyperparameter check (validation only)

`npm run tune` trains every combination of hidden units (16, 32, 64) and learning rate (0.001, 0.003) for
30 epochs, on all stocks and both feature sets, with seed 42. The score is the mean of the best validation
MSE. The testing segment is never read. Results: `data/tuning/tuning.json`.

**Result** (validation MSE, lower is better; mean of the best epoch of each run over all stocks, both feature sets and all three models):

| Hidden units | Learning rate | Mean best validation MSE |
| --- | --- | --- |
| 16 | 0.001 | 0.0933 |
| 16 | 0.003 | 0.0467 |
| 32 | 0.001 | 0.0533 (previous default) |
| 32 | 0.003 | 0.0211 |
| 64 | 0.001 | 0.0206 |
| **64** | **0.003** | **0.0090 (chosen)** |

The previous default (32 hidden units, learning rate 0.001, 20 epochs) was about six times worse on validation,
so it was replaced. The chosen configuration is hidden 64 and learning rate 0.003. Batch size 32 was kept.

**Epoch budget:** the best epoch of most runs was 28–30 of the 30 tuned epochs, so the validation loss was still
falling at the end. Twenty epochs is therefore a limited budget. The final runs use 20 epochs, the same budget
as before. A longer budget (for example 50 epochs) is a possible next check; it has not been run.

## Results

Test-period R² (mean ± standard deviation over 5 seeds, 503 test days, 2024-2026). Final configuration: hidden 64, learning rate 0.003, batch 32, 20 epochs.

| Stock | Input | SRNN (baseline) | GRU | LSTM |
| --- | --- | --- | --- | --- |
| AAPL | price only | 0.931 ± 0.006 | 0.966 ± 0.004 | 0.934 ± 0.022 |
| AAPL | price + tone | 0.921 ± 0.012 | 0.964 ± 0.011 | 0.943 ± 0.012 |
| MSFT | price only | 0.950 ± 0.008 | 0.964 ± 0.003 | 0.942 ± 0.009 |
| MSFT | price + tone | 0.950 ± 0.011 | 0.966 ± 0.004 | 0.950 ± 0.003 |
| NVDA | price only | -0.514 ± 0.149 | 0.088 ± 0.082 | -0.342 ± 0.243 |
| NVDA | price + tone | -0.478 ± 0.159 | 0.162 ± 0.314 | -0.558 ± 0.428 |
| TSLA | price only | 0.942 ± 0.007 | 0.941 ± 0.005 | 0.918 ± 0.009 |
| TSLA | price + tone | 0.937 ± 0.015 | 0.937 ± 0.005 | 0.902 ± 0.007 |

**Reading these results:**

- AAPL, MSFT and TSLA: all models reach R² of about 0.90–0.97. Adding the tone changes R² by less than one standard deviation for most models, so the tone effect is not established.
- **NVDA is an outlier and the results are not usable as they stand.** NVDA traded between roughly 9 and 50 in the training period, and between 94 and 239 in the test period. Every test price is above the training maximum. The MinMax scaler is fitted on training data only, so test prices map to values between 2 and 5, which the network never saw during training. The models cannot extrapolate, so their predictions stay below about 176. A fix needs a design decision: for example, scaling per window, or predicting returns instead of price levels.
- The PERSIST baseline (tomorrow = today) is not part of the final run.

## Commands

| Command | What it does | Needs |
| --- | --- | --- |
| `npm run dev` | Starts the dashboard | — |
| `npm run build` | Production build | — |
| `npm run lint` | ESLint | — |
| `npm run download-prices` | Downloads the prices once for the fixed period (`data/prices/`) | Yahoo access |
| `npm run fetch-transcripts` | Downloads transcripts (resumable; free quota is 25 requests per day) | `ALPHAVANTAGE_API_KEY` in `.env.local` |
| `npm run fetch-earnings-dates` | Downloads the real report dates (one request per stock) | `ALPHAVANTAGE_API_KEY` |
| `npm run build-tone` | Scores the transcripts and writes the tone per call, with coverage warnings | cached transcripts and report dates |
| `npm run verify-transcripts` | Checks each transcript against its report date and fiscal year | cached files |
| `npm run tune` | Hyperparameter check on the validation segment (long: 1–2 hours) | Python 3 with PyTorch |
| `npm run train` | Runs `build-tone`, then trains all stocks, feature sets and seeds in Python | Python 3 with PyTorch |
| `npm run test:ml` | Runs the Python unit tests | Python 3 with PyTorch |

Install the Python packages once: `python -m pip install -r ml/requirements.txt`.
`scripts/py.mjs` runs Python from `.venv` if one exists, otherwise from `python3` or `python`.

Before `npm run train`, commit the current `data/results/`, because it is overwritten.

## Project structure

```
ml/                           Python training (PyTorch)
  config.py                   settings, split, seeds, tuning grid, feature sets
  data.py                     fixed-range price storage, tone per day, coverage warnings
  download_prices.py          downloads the prices once
  models.py                   SRNN / GRU / LSTM
  pipeline.py                 split, per-window scaling, training with validation, loss history, seeds, artifact
  metrics.py                  RMSE, MAE, MAPE, R²
  tune.py                     hyperparameter check on the validation segment
  run.py                      CLI: python ml/run.py [--stock] [--seeds] [--features] [--epochs] [--hidden] [--lr]
  test_pipeline.py            unit tests
scripts/
  build-tone.mjs              transcripts → tone per call (LM dictionary, relative z-score, report dates)
  verify-transcripts.mjs      transcript ↔ report date ↔ fiscal year checks
  fetch-transcripts.mjs       Alpha Vantage transcripts (resumable)
  fetch-earnings-dates.mjs    Alpha Vantage report dates
  py.mjs                      runs Python (venv-aware)
  lib/tone.mjs, lib/fiscal.mjs
data/
  prices/                     fixed-range daily prices (CSV) and manifest
  results/                    dashboard data (committed)
  tuning/                     hyperparameter check results
  verification/               transcript verification report
  transcripts/                tone per call (committed); raw transcripts are git-ignored
  earnings/                   real report dates (committed)
  dictionaries/               Loughran–McDonald word lists
app/                          page and /api/predict route
components/dashboard/         stock view, charts, tables, loss curves, ui helpers
lib/types.ts                  types of the results file
```

## Dictionary source and citation

The LM word lists come from `LM.csv` in the `pysentiment2` package (version 0.1.1), which contains the
Loughran–McDonald master dictionary. Only the positive, negative and uncertainty flags are kept, as
`data/dictionaries/lm-words.json`.

Loughran, T. and McDonald, B. (2011). *When Is a Liability Not a Liability? Textual Analysis, Dictionaries,
and 10-Ks.* Journal of Finance, 66(1), 35–65.

## Deploying to Vercel

Vercel builds the Next.js app and serves the committed results. No key is needed on Vercel, and the Python
training is not run there. Retrain locally, commit `data/results/` and `data/transcripts/*.tone.json`, then
deploy. `.vercelignore` leaves out the raw transcripts and the Python cache.

## Environment

| Variable | Used by | Where |
| --- | --- | --- |
| `ALPHAVANTAGE_API_KEY` | `fetch-transcripts.mjs`, `fetch-earnings-dates.mjs` | `.env.local` on your machine (git-ignored). Never sent to the browser. |

Yahoo needs no key.

## Limitations

- **Tone is a dictionary count**, not an NLP model. Audio is not processed.
- **Relative tone needs history:** the first four calls per company have tone 0.
- **Transcript coverage:** Alpha Vantage's free quota is 25 requests per day, and a quarter that has not been
  published yet has no transcript. The coverage warnings show what is missing.
- **Study period:** fixed to 2016-01-01 → 2026-01-01. The first 60 trading days only serve as the input window.
- **Access control is not implemented.** Free (25 transcripts) and paid tiers would need user accounts and a
  database, which the project does not have.

## Appendix: the `.next/` folder

`.next/` is the Next.js build output. It is git-ignored and safe to delete. Next.js rebuilds it on the next
`npm run dev` or `npm run build`. If the dashboard shows stale pages or manifest errors, stop the dev server
and run:

```powershell
Remove-Item -Recurse -Force .next
npm run dev
```
