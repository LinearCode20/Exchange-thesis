# Stock Price Prediction Dashboard — Project Documentation

This document explains the whole project from start to finish: the research aim, the method, the data, the models,
the results, the software, and the purpose of each file. It describes the implementation as it is now, including its
limitations.

**Not financial advice.** The project is for thesis and educational use only.

---

## 1. Project aim and objectives

**Aim.** Compare three recurrent neural networks for next-day stock price prediction, and test whether earnings-call
information (the tone of the call transcript) improves the prediction.

**Objectives.**

1. Build a reproducible pipeline: fixed data period, fixed splits, fixed random seeds.
2. Compare the **SRNN** (baseline) with the **GRU** and **LSTM** (proposed models) on four stocks: AAPL, MSFT, NVDA and
   TSLA.
3. Compare two input sets: **historical price only** and **historical price + earnings-call tone**.
4. Choose hyperparameters on a validation set only, never on the test set.
5. Report results honestly: mean and standard deviation over several seeds.
6. Present the results in an interactive dashboard.

---

## 2. Research methodology

### 2.1 Data period and splits

- **Study period:** 2016-12-01 to 2026-12-01 (end exclusive), fixed in `data/period.json`. Prices cover 2,512 trading
  days per stock (2016-12-01 to 2026-11-30).
- **Chronological split** of the daily series (AAPL dates shown):

| Segment | Share | Windows / days | Dates | Used for |
| --- | --- | --- | --- | --- |
| Training | 70% of days | 1,698 windows | 2017-03-01 → 2023-11-27 | fitting the weights |
| Validation | 10% of days | 251 windows | 2023-11-28 → 2024-11-25 | choosing the best epoch and the hyperparameters |
| Testing | final 20% | 503 days | 2024-11-26 → 2026-11-30 | reporting the results, once per run |

The test segment is never used for any choice. Splits are chronological, so no future information enters training.

### 2.2 Input and target

- **Window:** the 60 trading days before the day being predicted.
- **Target:** the **daily return** of that day (% change from the previous close), divided by the standard deviation of
  the training returns. The predicted price is `previous close × (1 + predicted return / 100)`. An earlier version
  predicted the price level; the models then learned to copy the last close (section 12.4), so the target was changed.
- **Input set 1 (price only):** two values per day: the scaled daily return (clipped at ±10 standard deviations) and the
  position of the close inside the window's own min–max range (0 = lowest close of the window, 1 = highest).
- **Input set 2 (price + tone):** the same two values plus the earnings-call tone.
- **Scaling:** the return scale comes from the training days only; the min–max position uses only the window's own days.
  Neither uses future data.

### 2.3 Models

| Model | Role | Implementation |
| --- | --- | --- |
| SRNN (simple recurrent network) | Baseline | `torch.nn.RNN` with tanh |
| GRU (gated recurrent unit) | Proposed | `torch.nn.GRU` |
| LSTM (long short-term memory) | Proposed | `torch.nn.LSTM` |

All three have the same hidden size (64), the same output layer (one linear unit), the same optimizer (Adam), the same
learning rate (0.003), batch size (32), number of epochs (20) and gradient clipping (norm 1.0). The loss is the mean
squared error (MSE).

### 2.4 Training and model selection

- After every epoch, the training MSE and the validation MSE are recorded.
- The weights of the epoch with the **lowest validation MSE** are kept. This is the model that is tested.
- Every model and input set is trained with **five seeds** (42 to 46). Results are reported as
  **mean ± standard deviation** over these seeds.

### 2.5 Hyperparameter check (validation only)

`ml/tune.py` tried every combination of hidden size (16, 32, 64) and learning rate (0.001, 0.003), for 30 epochs, on all
stocks and both input sets, with one seed. The score is the mean of the best validation MSE.

| Hidden | Learning rate | Mean best validation MSE |
| --- | --- | --- |
| 16 | 0.001 | 0.0933 |
| 16 | 0.003 | 0.0467 |
| 32 | 0.001 | 0.0533 (earlier default) |
| 32 | 0.003 | 0.0211 |
| 64 | 0.001 | 0.0206 |
| **64** | **0.003** | **0.0090 (chosen)** |

The chosen configuration is hidden 64 and learning rate 0.003. Most runs reached their best epoch near the end of the 30
tuned epochs, so 20 epochs may be a limited budget. This tuning was run **before** the return target was introduced (it
predicted the price level), so the choice should be re-checked with `npm run tune` under the current target.

### 2.6 Evaluation

On the test segment, the predictions are made at four **horizons** (1, 5, 20 and 60 trading days ahead):

- **1 day ahead:** each test day is predicted from the 60 real days before it.
- **h days ahead:** each test day is predicted from the close h trading days earlier. The model predicts the next day,
  adds that prediction to its window as if it were real, and repeats h times (recursive forecast). The tone is held at
  its value on the forecast origin, because later calls are not known yet. Errors build up over the horizon, which is
  where the three architectures differ.

The predictions are compared with the actual closes using:

- **RMSE** (root mean squared error, in dollars),
- **MAE** (mean absolute error, in dollars),
- **MAPE** (mean absolute percentage error),
- **R²** (coefficient of determination; 1 is perfect, 0 means no better than predicting the mean),
- **Direction accuracy** (% of days on which the predicted move, up or down from the origin close, had the right sign).

---

## 3. Project architecture and workflow

The project has two halves that meet through committed result files.

```
            OFFLINE (run by the researcher, on a computer)
┌──────────────────────────────────────────────────────────────────────────┐
│ Yahoo Finance ──► ml/download_prices.py ──► data/prices/*.csv            │
│ Alpha Vantage ──► scripts/fetch-earnings-dates.mjs ──► data/earnings/    │
│ Alpha Vantage ──► scripts/fetch-transcripts.mjs ──► data/transcripts/    │
│ transcripts + LM dictionary ──► scripts/build-tone.mjs ──► tone files    │
│ prices + tone ──► ml/run.py (PyTorch) ──► data/results/*.json            │
│ ml/tune.py ──► data/tuning/tuning.json                                   │
└──────────────────────────────────────────────────────────────────────────┘
                                   │  (committed to git)
                                   ▼
            ONLINE (the dashboard, hosted on Vercel or run locally)
┌──────────────────────────────────────────────────────────────────────────┐
│ Browser ──► app/page.tsx (selectors) ──► components/dashboard/StockView  │
│                     │                                                     │
│                     └──► GET /api/predict?symbol=… (app/api/predict)      │
│                              │  returns data/results/<SYMBOL>.json        │
│                              ▼                                             │
│                    charts and tables (Recharts, Tailwind)                 │
└──────────────────────────────────────────────────────────────────────────┘
```

**Workflow, step by step:**

1. Download the daily prices once for the fixed period (`npm run download-prices`).
2. Download the real report dates of each company (`node scripts/fetch-earnings-dates.mjs`).
3. Download the earnings-call transcripts, one per fiscal quarter (`npm run fetch-transcripts`).
4. Score each transcript and build the tone per call (`npm run build-tone`).
5. Check the transcripts against their report dates (`npm run verify-transcripts`).
6. Optionally re-check the hyperparameters on the validation set (`npm run tune`).
7. Train all models, feature sets and seeds (`npm run train`, which runs `ml/run.py`).
8. Run the tests (`npm run test:ml`) and the dashboard (`npm run dev`).
9. Commit the results and deploy to Vercel. The dashboard only reads committed files, so it needs no key and no Python.

---

## 4. Programming languages and their purposes

| Language | Where | Purpose |
| --- | --- | --- |
| **Python 3** | `ml/` | Data loading, the neural networks (PyTorch), training, evaluation, tuning, and tests. |
| **JavaScript (Node.js, ES modules)** | `scripts/` | Downloading transcripts and report dates, scoring the tone, verifying the data, and running Python from npm. |
| **TypeScript and TSX** | `app/`, `components/`, `lib/` | The Next.js dashboard: pages, charts, tables and the types of the result files. |
| **CSS** (through Tailwind) | `app/globals.css`, class names in components | Colours, layout and the look of the dashboard. |
| **JSON and CSV** | `data/` | Stored data: prices (CSV), results, tone and report dates, and configuration. |

---

## 5. Technologies, frameworks, libraries and tools

### Machine learning (Python)

| Package | Why it is used | Where |
| --- | --- | --- |
| **PyTorch** (`torch`) | Builds and trains the SRNN, GRU and LSTM models, and computes the gradients automatically. | `ml/models.py`, `ml/pipeline.py` |
| **NumPy** | Arrays for windows, scaling and metrics. | `ml/pipeline.py`, `ml/metrics.py` |
| **requests** | Downloads the daily prices from Yahoo Finance. | `ml/data.py`, `ml/download_prices.py` |
| Python standard library (`unittest`, `json`, `csv`, `dataclasses`) | Tests, file reading and writing, and the configuration. | `ml/` |

### Frontend (JavaScript and TypeScript)

| Tool | Why it is used | Where |
| --- | --- | --- |
| **Next.js 16** (App Router) | The web framework: pages, the API route, and the production build. | `app/` |
| **React 19** | Builds the user interface from components, and manages state (selectors and loaded data). | `components/`, `app/page.tsx` |
| **Recharts** | Draws the line charts (price history, test predictions, loss curves). | `components/dashboard/*Chart.tsx` |
| **Tailwind CSS 4** | Utility classes for layout and spacing. | `app/globals.css`, components |
| **TypeScript 5** | Type checking of the result files and components. | `lib/types.ts`, all `.ts` and `.tsx` files |
| **ESLint** | Finds mistakes and bad patterns in the code. | `eslint.config.mjs` |

### Data and services

| Service or resource | Why it is used | Where |
| --- | --- | --- |
| **Yahoo Finance** (chart endpoint) | Daily prices, no key needed. | `ml/data.py` |
| **Alpha Vantage** (`EARNINGS_CALL_TRANSCRIPT`, `EARNINGS`) | Earnings-call transcripts and the real report dates. Needs a free key. | `scripts/fetch-transcripts.mjs`, `scripts/fetch-earnings-dates.mjs` |
| **Loughran–McDonald financial sentiment dictionary** | The word lists for positive, negative and uncertainty words in financial text. | `data/dictionaries/lm-words.json` |
| **Vercel** | Hosts the dashboard (optional). | `.vercelignore` |
| **Git and GitHub** | Version control. | `.gitignore` |

---

## 6. Data sources and data collection

| Data | Source | How it is collected | Stored in |
| --- | --- | --- | --- |
| Daily closes and volumes | Yahoo Finance | `npm run download-prices`, once for the fixed period | `data/prices/<SYMBOL>.csv` and `manifest.json` |
| Real earnings report dates | Alpha Vantage `EARNINGS` | `fetch-earnings-dates.mjs`, one request per stock | `data/earnings/<SYMBOL>.json` |
| Earnings-call transcripts | Alpha Vantage `EARNINGS_CALL_TRANSCRIPT` | `fetch-transcripts.mjs`, one request per fiscal quarter | `data/transcripts/<SYMBOL>/` (raw, git-ignored) |
| Financial sentiment words | Loughran & McDonald (2011), via the `pysentiment2` package | Word flags were extracted once | `data/dictionaries/lm-words.json` |

**Coverage.** For each company there are 40 fiscal quarters inside the study period. All 160 transcripts (4 companies ×
40 quarters) are present, and each one is matched to its real report date.

**Fiscal quarters.** Companies do not share the same year end. Alpha Vantage labels transcripts by fiscal year (for
example, NVDA "2024 Q1" ends in April 2023). The fiscal year-end month of each company is stored in
`scripts/lib/fiscal.mjs` (AAPL September, MSFT June, NVDA January, TSLA December), and the quarter end is computed from
it. This quarter end is matched to the `fiscalDateEnding` of the EARNINGS data.

**Missing data.** A transcript that is empty or returns an API note is not saved as valid. It is recorded in
`data/transcripts/unavailable.json` with the reason and the date, and it is retried after 30 days. A saved file is
checked for real text before it is used, so an empty or broken file is fetched again. Quarters without a usable
transcript are listed in a warning, and they get a neutral tone (0). Nothing is filled with an invented value.

**Free API limit.** Alpha Vantage's free key allows 25 requests per day. The fetch script stops when the limit is
reached and continues on the next run.

---

## 7. Data preprocessing

1. **Prices:** only trading days with a closing price are kept. Days without a close are skipped.
2. **Windows:** for each day, the 60 previous days form the input.
3. **Returns and scaling:** daily returns are divided by the standard deviation of the training returns; the close
   position is scaled to [0, 1] within each window (section 2.2).
4. **Tone per day:** almost all calls are held after the market close ("post-market"; 3 MSFT calls are "pre-market").
   Either way the call is public by the evening of its report date D, so its tone is put on day D's row. The model only
   reads the rows before the day it predicts, so the tone is first used for the close of D + 1, the day the market
   reacts to an after-close call. (An earlier version waited one more day, so the reaction day was predicted with the
   old tone.) Calls without a known report time still count only from the day after D. The value is held until the next
   call; before the first call it is 0 (neutral). A call never affects a prediction made before it was published.

---

## 8. Earnings-call transcript processing and sentiment analysis

1. **Raw text.** The transcript is the list of spoken turns (speaker and text). The turns are joined into one text.
2. **Word counting.** The text is split into lowercase words. Each word is counted if it is in the Loughran–McDonald
   positive list (354 words), negative list (2,355 words), or uncertainty list (297 words). No other words are used.
3. **Raw tone.** `tone = (positive − negative) / (positive + negative)`, a value between −1 and +1. If the text has no
   positive or negative words, the tone is 0.
4. **Relative tone (used by the model).** Management speech is usually upbeat, so the raw tone is nearly always positive,
   and it would carry little information. The model therefore uses the **z-score of the call's raw tone against the
   company's earlier calls only**. The first four calls of each company have no relative tone (value 0). The z-score is
   clipped at ±3 standard deviations and divided by 3, which gives a value between −1 and +1.
5. **Use in the model.** The relative tone is the third input of the "price + tone" model, first used for the close of
   the trading day after the report date (preprocessing step 4).
6. **Tone check.** Because the tone only changes when a new call is published, the 1-day results are also reported on the
   first 5 trading days after each call (the market's reaction window) and on all other days. This is where a tone
   effect should show up first. These numbers are stored in the result files (`byDays`); they are not shown on the
   dashboard.

**Verification.** `npm run verify-transcripts` checks that each transcript is matched to a real report date, that the
report comes 0 to 90 days after the quarter end, and that the text mentions the fiscal year (2-digit forms such as
"fiscal '18" are accepted). All 160 transcripts pass.

---

## 9. Model architecture, training and testing process

**Architecture (all three models):**

```
input: 60 days × (2 or 3) values  →  recurrent layer (SRNN / GRU / LSTM, 64 units)
                                   →  last hidden state  →  linear layer  →  one value (scaled next-day return)
```

**Training (for each model, input set and seed):**

1. Shuffle the training windows in each epoch.
2. Update the weights in mini-batches of 32 with Adam (learning rate 0.003). Gradients are clipped to norm 1.0.
3. After the epoch, compute the training MSE and the validation MSE, and store them.
4. Keep the weights of the epoch with the lowest validation MSE.
5. Repeat for 20 epochs.

**Testing:** the kept model predicts each test day from the 60 real days before it. The predictions are converted to prices
and compared with the actual closes.

**Loss curves.** The dashboard shows the training and validation MSE for every epoch. A validation curve that rises while
the training curve keeps falling would mean overfitting. Both curves staying high would mean underfitting.

---

## 10. Prediction methodology and performance evaluation

- **What is predicted:** the closing price of the next trading day, for every day of the test period.
- **What is not predicted:** there is **no future forecast** beyond the data. The earlier 60-day forecast and the
  predicted-vs-actual tracking were removed.
- **Metrics:** RMSE, MAE, MAPE and R², computed on the test period in real prices, as mean ± standard deviation over five
  seeds.
- **Reading R²:** R² is high for any series that changes slowly, so a high R² on its own does not show predictive
  skill.

---

## 11. Frontend and backend functionality and their integration

### Backend

There is **no separate Python server** in the running system. The "backend" is:

- the **Python training pipeline** (offline), which writes the results, and
- the **Next.js API route** `app/api/predict/route.ts`, which returns the committed result file for a stock.

The API route imports the four JSON files with static imports, so the data is bundled with the app. It works on Vercel
without any file-system access. The route returns HTTP 404 for an unknown stock.

### Frontend

| Part | File | What it does |
| --- | --- | --- |
| Page | `app/page.tsx` | Title, selectors (stock, model, input features), and the stock view. |
| Stock view | `components/dashboard/StockView.tsx` | Loads one stock from `/api/predict` and lays out all the sections. While a new stock loads, the previous one stays on screen, dimmed. |
| Summary tiles | `components/dashboard/ui.tsx` | "10 Years" and "80 / 20" cards. |
| Warning banner | `StockView.tsx` | Shown when transcript coverage is incomplete on the price + tone view. |
| Price history | `PriceHistoryChart.tsx` | Ten years of closes, with the test-period predictions drawn over the test period. |
| Test chart | `TestChart.tsx` | Actual prices against each model's predictions on the test period. |
| Metrics | `MetricsTables.tsx` | Model performance (mean ± std) and the price-only against price + tone comparison. |
| Loss curves | `LossChart.tsx` | Training and validation MSE per epoch. |
| Predictions table | `PredictionTable.tsx` | Every test day: actual price, each model's prediction, and the error in %. |
| Earnings calls | `CallsTable.tsx` | Each call: report date, positive and negative word counts, raw tone, relative tone, and tone used. |
| Types | `lib/types.ts` | The shape of a result file, so TypeScript can check the data. |

**Integration.** The browser asks `/api/predict?symbol=AAPL`. The route returns the JSON. `StockView` checks that the file
has the current format (for example, the seeds and the loss history). If it does not, the page asks for a new training
run instead of crashing. The charts and tables then read the fields they need.

---

## 12. Experimental results and findings

### 12.1 Results of the final run (return target, 5 seeds, test period)

RMSE in dollars on the test period (503 days), mean ± standard deviation over five seeds. Lower is better. Bold = best
model. All horizons are stored in the result files.

| Stock | Input set | Days ahead | SRNN | GRU | LSTM |
| --- | --- | --- | --- | --- | --- |
| AAPL | price only | 1 | 4.54 ± 0.01 | 4.52 ± 0.02 | **4.49** ± 0.02 |
| AAPL | price only | 20 | 18.01 ± 0.18 | **17.68** ± 0.08 | 17.87 ± 0.13 |
| AAPL | price only | 60 | 29.67 ± 1.12 | 28.16 ± 0.52 | **28.14** ± 0.29 |
| AAPL | price + tone | 1 | 4.54 ± 0.01 | 4.54 ± 0.01 | **4.51** ± 0.03 |
| AAPL | price + tone | 20 | **18.16** ± 0.19 | 18.59 ± 0.64 | 18.72 ± 0.83 |
| AAPL | price + tone | 60 | **29.60** ± 0.65 | 30.39 ± 1.86 | 31.51 ± 3.46 |
| MSFT | price only | 1 | 8.20 ± 0.03 | **8.18** ± 0.03 | 8.18 ± 0.03 |
| MSFT | price only | 20 | 36.95 ± 0.34 | 37.07 ± 0.24 | **36.74** ± 0.27 |
| MSFT | price only | 60 | 65.72 ± 1.20 | **65.66** ± 0.77 | 65.80 ± 1.43 |
| MSFT | price + tone | 1 | **8.20** ± 0.04 | 8.20 ± 0.02 | 8.24 ± 0.05 |
| MSFT | price + tone | 20 | 36.70 ± 0.36 | 37.14 ± 0.45 | **36.67** ± 0.32 |
| MSFT | price + tone | 60 | **64.90** ± 1.83 | 65.76 ± 1.48 | 65.37 ± 1.53 |
| NVDA | price only | 1 | 5.08 ± 0.03 | 5.01 ± 0.05 | **4.98** ± 0.04 |
| NVDA | price only | 20 | 25.71 ± 2.54 | 24.99 ± 4.33 | **20.09** ± 1.15 |
| NVDA | price only | 60 | 57.75 ± 10.75 | 56.41 ± 19.20 | **34.09** ± 5.63 |
| NVDA | price + tone | 1 | 5.07 ± 0.07 | 5.02 ± 0.03 | **5.00** ± 0.04 |
| NVDA | price + tone | 20 | 24.38 ± 4.56 | 23.29 ± 2.20 | **21.68** ± 1.10 |
| NVDA | price + tone | 60 | 52.54 ± 19.68 | 47.99 ± 10.72 | **40.81** ± 5.49 |
| TSLA | price only | 1 | 12.68 ± 0.08 | 12.75 ± 0.10 | **12.66** ± 0.11 |
| TSLA | price only | 20 | 55.63 ± 5.50 | **52.63** ± 2.20 | 52.72 ± 4.57 |
| TSLA | price only | 60 | 113.97 ± 27.05 | **99.13** ± 14.35 | 103.77 ± 25.07 |
| TSLA | price + tone | 1 | **12.64** ± 0.03 | 12.70 ± 0.05 | 12.70 ± 0.09 |
| TSLA | price + tone | 20 | 52.42 ± 2.24 | 55.06 ± 3.24 | **51.57** ± 1.15 |
| TSLA | price + tone | 60 | 103.04 ± 12.35 | 118.15 ± 18.63 | **92.60** ± 3.61 |

### 12.2 What these results show

- **1 day ahead, the three models are almost identical.** Daily returns are close to unpredictable, so every model
  predicts a small move and its line sits on the actual price. Direction accuracy is 49–53%, close to a coin flip.
- **At longer horizons the models differ clearly.** Each model is rolled forward on its own predictions, so the
  differences between the architectures build up. For example, at 60 days on NVDA (price only), LSTM has an RMSE of about
  34 against about 58 for SRNN; on TSLA (price + tone), LSTM has about 93 against about 118 for GRU. The gated models (GRU,
  LSTM) are usually more stable than the simple RNN over long horizons.
- **The tone input changes the long-horizon results** (for example NVDA and TSLA at 60 days), but not in one consistent
  direction across stocks.

### 12.3 Earlier price-level results

An earlier version predicted the scaled price level with per-window min–max scaling. All three models then reached
R² ≈ 0.95–0.99, but only by copying the last close of the window: the results matched "yesterday's close" to three
decimals, and the three models gave the same lines. This is why the target was changed to the daily return, and why the
multi-day horizons were added.

### 12.4 Possible next steps

- Re-run `npm run tune` under the return target (section 2.5).
- Add a statistical test (Diebold–Mariano) to check whether the RMSE differences between models are significant.
- Train direct multi-day models (one output per horizon) and compare them with the recursive forecast.

---

## 13. Purpose of the main files and folders

### 13.1 Top level

| File or folder | Purpose |
| --- | --- |
| `README.md` | This document. |
| `package.json` | Lists the JavaScript packages and the npm commands (`dev`, `build`, `train`, and so on). |
| `package-lock.json` | Exact versions of the JavaScript packages (generated automatically). |
| `tsconfig.json` | TypeScript settings. |
| `next.config.ts` | Next.js settings (none are needed). |
| `eslint.config.mjs` | Lint rules. |
| `postcss.config.mjs` | Tailwind setup. |
| `next-env.d.ts` | Generated Next.js type file. |
| `.env.example` | Lists the variables the project needs. |
| `.env.local` | Your own secret key (not in git). |
| `.gitignore` | Files that git must not track (for example `node_modules`, `.env.local`, raw transcripts). |
| `.vercelignore` | Files that are not uploaded to Vercel (raw transcripts and the Python cache). |

### 13.2 `ml/` — Python training

| File | Purpose |
| --- | --- |
| `config.py` | All settings in one place: window, hidden size, learning rate, epochs, batch size, split, seeds, tuning grid, stock names, feature sets. |
| `data.py` | Loads the saved prices, reads the tone per day, and reports missing tone data as warnings. |
| `download_prices.py` | Downloads the prices for the fixed period once and saves them. |
| `models.py` | Defines the three networks (SRNN, GRU, LSTM). |
| `pipeline.py` | Runs one stock: split, return inputs and target, training with validation, 1-day and recursive multi-day test forecasts, loss history, and the result file. |
| `metrics.py` | Computes RMSE, MAE, MAPE, R² and direction accuracy. |
| `run.py` | Command-line entry point. Trains all stocks, feature sets and seeds, and writes `data/results/`. |
| `tune.py` | Checks the hyperparameter grid on the validation set and writes `data/tuning/tuning.json`. |
| `test_pipeline.py` | 31 unit tests: split sizes, return inputs and target, recursive forecast (no look-ahead), tone timing (reaction day, no look-ahead), post-call days, warnings, model shapes, training, and metrics. |
| `requirements.txt` | Python packages: torch, numpy, requests. |

### 13.3 `scripts/` — data collection and checks (Node.js)

| File | Purpose |
| --- | --- |
| `fetch-transcripts.mjs` | Downloads transcripts for each fiscal quarter. Validates saved files, records unavailable quarters, and respects the daily limit. |
| `fetch-earnings-dates.mjs` | Downloads the real report dates (one request per stock). |
| `build-tone.mjs` | Scores the transcripts and writes the tone per call, with coverage warnings. |
| `verify-transcripts.mjs` | Checks each transcript against its report date and fiscal year, and writes a report. |
| `py.mjs` | Runs Python from the npm scripts (uses a virtual environment if one exists). |
| `lib/fiscal.mjs` | Fiscal year-ends, quarter ends, the study period, and the list of quarters with real report dates. |
| `lib/tone.mjs` | Counts the dictionary words and computes the raw tone and the uncertainty. |

### 13.4 `app/`, `components/`, `lib/` — dashboard

| File | Purpose |
| --- | --- |
| `app/page.tsx` | Page with the stock buttons and the selectors. |
| `app/layout.tsx` | Page wrapper, title and description. |
| `app/globals.css` | Colours and base styles. |
| `app/api/predict/route.ts` | Returns the result file of a stock. |
| `components/dashboard/StockView.tsx` | Loads one stock and lays out the sections. |
| `components/dashboard/PriceHistoryChart.tsx` | Ten-year price chart with predictions. |
| `components/dashboard/TestChart.tsx` | Actual against predicted, on the test period. |
| `components/dashboard/MetricsTables.tsx` | Metric tables. |
| `components/dashboard/LossChart.tsx` | Loss curves per epoch. |
| `components/dashboard/PredictionTable.tsx` | Test-day table. |
| `components/dashboard/CallsTable.tsx` | Earnings-call table. |
| `components/dashboard/ui.tsx` | Shared cards, selectors, colours and formatters. |
| `lib/types.ts` | Types of the result file. |

### 13.5 `data/` — stored data

| Folder or file | Contents |
| --- | --- |
| `period.json` | The fixed study period. |
| `prices/` | Daily prices (CSV) for each stock, and a manifest with the download details. |
| `earnings/` | Real report dates for each stock. |
| `transcripts/<SYMBOL>.tone.json` | The tone of each call (committed). |
| `transcripts/<SYMBOL>/` | Raw transcripts (git-ignored). |
| `transcripts/unavailable.json` | Quarters without a usable transcript, with the reason and the dates. |
| `dictionaries/lm-words.json` | Loughran–McDonald positive, negative and uncertainty words. |
| `results/` | One result file per stock: the data the dashboard shows. |
| `tuning/tuning.json` | The hyperparameter check results. |
| `tuning/tuning-2016-12-to-2026-11.json` | Earlier tuning result, kept for comparison. |
| `verification/transcripts.json` | The transcript verification report. |

---

## 14. Current limitations

1. **No reference forecast.** The models are compared only with each other. The RMSE values show which model is
   best, but not whether any model predicts better than a simple rule such as "the price stays the same".
2. **The tone has no visible effect** in the current models (section 12.2).
3. **Hyperparameters were chosen under an earlier scaling.** The validation check ran before the per-window scaling.
4. **Epoch budget.** Most best epochs were close to the end of the 30 tuned epochs, so 20 epochs may be too few.
5. **Tone is a dictionary count,** not a language model. Audio is not analysed, and the word lists are general financial
   lists, not tuned for earnings calls.
6. **Relative tone needs history.** The first four calls of each company have no relative tone.
7. **Call timing.** The real report dates come from Alpha Vantage. Whether a call happens before or after the market
   closes is only partly used.
8. **Free data limits.** Alpha Vantage's free key allows 25 requests per day, and some quarters may have no transcript.
9. **Limited model comparison.** Only three architectures are compared, with one hidden size and one learning rate after
   tuning.
10. **Access control is not implemented.** Free (25 transcripts) and paid access would need user accounts and a database,
    which the project does not have.
11. **Results are committed by hand.** The dashboard shows what was committed, and Vercel cannot run training.

---

## 15. Setup and commands

```bash
npm install                                    # JavaScript packages
python -m pip install -r ml/requirements.txt   # Python packages (PyTorch, NumPy, requests)
npm run dev                                    # dashboard at http://localhost:3000
```

| Command | What it does | Needs |
| --- | --- | --- |
| `npm run dev` | Starts the dashboard | — |
| `npm run build` | Production build | — |
| `npm run lint` | Lint check | — |
| `npm run download-prices` | Downloads the prices for the fixed period | Yahoo access |
| `npm run fetch-earnings-dates` | Downloads the real report dates | `ALPHAVANTAGE_API_KEY` |
| `npm run fetch-transcripts` | Downloads transcripts (resumable, daily limit) | `ALPHAVANTAGE_API_KEY` |
| `npm run build-tone` | Builds the tone per call | transcripts and dates |
| `npm run verify-transcripts` | Checks transcripts against report dates | files only |
| `npm run tune` | Hyperparameter check on the validation set (1–2 hours) | Python with PyTorch |
| `npm run train` | Builds the tone and trains all models (about 1.5 hours) | Python with PyTorch |
| `npm run test:ml` | Runs the 22 Python tests | Python with PyTorch |

**Key:** `ALPHAVANTAGE_API_KEY` goes in `.env.local` on your own machine. It is never sent to the browser.

---

## 16. Deployment

Vercel builds the Next.js dashboard and serves the committed results. No key is needed on Vercel, and the Python training
is not run there. To update the results: train locally, commit `data/results/` and the tone files, and deploy again.

---

## 17. Quality checks

| Check | Result |
| --- | --- |
| Python unit tests (`npm run test:ml`) | 22 pass |
| TypeScript type check | Clean |
| Lint | No errors |
| Production build | Passes |
| Transcript verification | 160 of 160 match their report dates |
| Price file | 2,512 trading days per stock |

---

## 18. Dictionary source and citation

The Loughran–McDonald word lists come from the `LM.csv` file in the `pysentiment2` package (version 0.1.1), which contains
the Loughran–McDonald master dictionary. Only the positive, negative and uncertainty flags are kept.

Loughran, T. and McDonald, B. (2011). *When Is a Liability Not a Liability? Textual Analysis, Dictionaries, and 10-Ks.*
Journal of Finance, 66(1), 35–65.

---

## 19. Reference: formulas

**Raw tone (per call):**

    toneRaw = (positive − negative) / (positive + negative)        if positive + negative > 0
    toneRaw = 0                                                   otherwise

**Uncertainty (per call):** `uncertainty = uncertainty words / all words`.

**Relative tone (z-score against the company's earlier calls only):**

    mean_k = average of toneRaw over the k earlier calls
    sd_k   = sample standard deviation of those calls (n − 1 in the denominator)
    z      = (toneRaw − mean_k) / sd_k          (0 if sd_k = 0)
    toneZ  = z                                    (null for the first 4 calls)
    tone   = clip(z, −3, +3) / 3                  (the value the model reads, in [−1, +1])

**Per-window scaling (for the prediction of day i):**

    lo    = min(close[i−60 … i−1])
    span  = max(close[i−60 … i−1]) − lo          (replaced by 1 if the window is flat)
    input = (close[j] − lo) / span,  for j in [i−60, i−1]
    target= (close[i] − lo) / span
    price = prediction × span + lo               (converted back after the model)

**Metrics (on the test period, in dollars):**

    RMSE = sqrt( mean( (pred − actual)² ) )
    MAE  = mean( |pred − actual| )
    MAPE = mean( |pred − actual| / actual ) × 100          (days with actual = 0 are skipped)
    R²   = 1 − Σ(pred − actual)² / Σ(actual − mean(actual))²

**Annualised volatility (stock statistics):** `std(daily returns) × sqrt(252) × 100`.

**Fiscal quarter end:** the fiscal year-end month is `M`; quarter `q` ends `M − 3 × (4 − q)` months later, or earlier when
the month is below 1 (then the year is one less). Example: NVDA (M = 1), fiscal 2024 Q1 → end of April 2023.

---

## 20. Reference: all parameters

| Parameter | Value | Where | Meaning |
| --- | --- | --- | --- |
| `window` | 60 | `ml/config.py` | Trading days in each input window. |
| `hidden` | 64 | `ml/config.py` | Hidden units of each recurrent layer. |
| `epochs` | 20 | `ml/config.py` | Training passes over the training windows. |
| `batch` | 32 | `ml/config.py` | Windows per gradient step. |
| `lr` | 0.003 | `ml/config.py` | Adam learning rate. |
| `clip_norm` | 1.0 | `ml/config.py` | Maximum gradient norm (gradients are scaled down above it). |
| `split_pct` | 80 | `ml/config.py` | First 80% of days = training + validation. |
| `val_pct` | 10 | `ml/config.py` | Validation = last 10% of all days (inside the first 80%). |
| `SEEDS` | 42–46 | `ml/config.py` | Five independent runs per model and input set. |
| `MODEL_SEED_OFFSET` | srnn 101, gru 202, lstm 303 | `ml/config.py` | Keeps the three models' random starts different. |
| `TUNING_GRID` | hidden 16/32/64, lr 0.001/0.003 | `ml/config.py` | Values tried in the validation check. |
| `TUNE_EPOCHS` | 30 | `ml/tune.py` | Epochs used in the validation check. |
| `MIN_HISTORY` | 4 | `scripts/build-tone.mjs` | Earlier calls needed before a relative tone exists. |
| `Z_CLIP` | 3 | `scripts/build-tone.mjs` | Clipping limit of the z-score (in standard deviations). |
| `RETRY_DAYS` | 30 | `scripts/fetch-transcripts.mjs` | Days before an unavailable transcript is asked again. |
| `SLEEP_MS` | 13000 | `scripts/fetch-transcripts.mjs` | Pause between requests (free-tier limit). |
| `EXPECTED_QUARTERS` | 40 | `ml/config.py` | Fiscal quarters per stock expected in the study period. |
| `MIN_RANGE` | 1e-8 | `ml/pipeline.py` | Smallest window range used for scaling (protects against division by zero). |
| Study period | 2016-12-01 → 2026-12-01 | `data/period.json` | Start inclusive, end exclusive. |

---

## 21. Reference: what the main functions do

**`ml/data.py`**

- `download_prices(symbol)`: downloads daily closes and volumes for the fixed period from Yahoo Finance.
- `save_prices` / `load_prices`: write and read the price CSV in `data/prices/`.
- `load_calls(symbol)`: reads the tone file of a stock (one entry per call).
- `daily_tone(dates, calls)`: gives every trading day its tone. A post-market or pre-market call is put on its report
  day's row (first used for the next day's close); the value is held until the next call.
- `post_call_mask(dates, calls, days)`: marks the first trading days after each call, for the tone check.
- `tone_coverage(...)`: counts the calls, the days without a tone signal, and prints warnings for missing calls.

**`ml/pipeline.py`**

- `split_bounds(n, cfg)`: returns where validation and testing start.
- `window_samples(closes, tone, targets, window, n_features)`: builds the inputs, the scaled targets, and the scaling
  numbers for each target day (per-window scaling).
- `train_one(...)`: trains one model with Adam and MSE. Records the loss after each epoch and keeps the weights of the best
  validation epoch.
- `run_feature_set(...)`: trains the three models for every seed on one input set, predicts the test period, and computes
  the metrics.
- `_aggregate(...)`: mean and standard deviation of the metrics over the seeds.
- `train_stock(...)`: runs everything for one stock and builds the result file (`data/results/<SYMBOL>.json`).

**`ml/models.py`**

- `RecurrentRegressor(kind, n_features, hidden)`: the SRNN, GRU or LSTM layer, followed by one linear output. It uses only
  the last hidden state to predict.

**`ml/metrics.py`**

- `evaluate(actual, predicted)`: RMSE, MAE, MAPE and R².

**`ml/run.py`**

- `main()`: reads the command-line options, trains the requested stocks, feature sets and seeds, and writes the files.

**`ml/tune.py`**

- `prepared(symbol, cfg)`: loads the closes and tone of one stock.
- `main()`: trains every configuration of the grid on the training and validation segments only, and writes
  `data/tuning/tuning.json` with the best configuration.

**`scripts/build-tone.mjs`**

- `extractText(...)`: gets the spoken text from a transcript response.
- `buildSymbol(symbol)`: scores every transcript of a stock, attaches its real report date, and computes the relative
  tone.
- `main()`: writes one tone file per stock with its coverage and warnings.

**`scripts/fetch-transcripts.mjs`**

- `isValidFile(file)`: checks that a saved transcript has text and no API note.
- `fetchQuarter(...)`: asks Alpha Vantage for one transcript.
- `classifyNote(json)`: recognises the quota, premium and other API messages.
- `main()`: fetches the missing transcripts, records unavailable ones, and stops at the daily limit.

**`scripts/lib/fiscal.mjs`**

- `fiscalQuarterEnd(symbol, fy, q)`: the last day of a fiscal quarter.
- `quarterList(symbol)`: the fiscal quarters whose real report date is inside the study period.

**`scripts/verify-transcripts.mjs`**

- Checks, for each transcript, the match with the report date, the lag, and the fiscal-year mention.

**`components/dashboard/StockView.tsx`**

- `StockView`: fetches a stock's results, shows the previous stock dimmed while a new one loads, and lays out the sections.
- `isCurrentResult(d)`: checks that a result file has the current format.
- `splitLabel(data)`: shows the train / validation / test shares.

**`app/api/predict/route.ts`**

- `GET`: returns the result file of the requested stock, or a 404 for an unknown stock.

---

## 22. Reference: data counts

| Stock | Fiscal quarters in the study period | Transcripts with a valid text | Report lag (days after quarter end) |
| --- | --- | --- | --- |
| AAPL | 40 | 40 | 25 to 34 (median 30) |
| MSFT | 40 | 40 | 18 to 31 (median 26) |
| NVDA | 40 | 40 | 8 to 28 (median 19) |
| TSLA | 40 | 40 | 18 to 53 (median 24) |

- Price rows per stock: 2,512 trading days (2016-12-01 to 2026-11-30).
- Test period per stock: 503 trading days (last 20%).
- Training windows per stock: 1,698. Validation windows per stock: 251.
- Raw transcript storage: about 9.4 MB (git-ignored).
