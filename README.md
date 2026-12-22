# Sid's Farm : Order Forecasting
## User Manual & Technical Reference

Daily milk demand forecast per city and product, issued every night at
22:05 IST so procurement can plan two to three days ahead.

| | |
|---|---|
| Dashboard | https://forecast-dashboard-qru2.onrender.com |
| Backend API | https://forecast-backend-pfa4.onrender.com |
| Cities forecast | **Hyderabad (HYD)** and **Bangalore (BLR)**. Pune (PNQ) and Vijayawada (VGA) are paused until HYD and BLR are approved |
| Products | A2 Buffalo Milk, Double Toned A2 Buffalo Milk, Cow Milk, A2 Desi Cow Milk, Skim Milk, Toned Milk, High Protein Toned Milk, Curd |

---

## Table of Contents

1. [What this system does](#1-what-this-system-does)
2. [Quick start — using the dashboard](#2-quick-start--using-the-dashboard)
3. [How a forecast is made](#3-how-a-forecast-is-made)
4. [The nightly issuance](#4-the-nightly-issuance)
5. [System architecture](#5-system-architecture)
6. [Data sources (Redash queries)](#6-data-sources-redash-queries)
7. [Models](#7-models)
8. [Festivals](#8-festivals)
9. [Accuracy and quality checks](#9-accuracy-and-quality-checks)
10. [Automation schedule](#10-automation-schedule)
11. [Settings](#11-settings)
12. [Running it locally](#12-running-it-locally)
13. [Operations](#13-operations)
14. [Troubleshooting and FAQ](#14-troubleshooting-and-faq)
15. [Repository layout](#15-repository-layout)

---

## 1. What this system does

Every night the system predicts how many units of each milk product each city
will sell on a future delivery day, and freezes that number as the **issued
forecast**:

| City | Lead time | Issued on | For delivery on |
|---|---|---|---|
| HYD | D-2 | e.g. Mon 22:05 | Wed |
| BLR | D-3 | e.g. Mon 22:05 | Thu |

An issued forecast is **immutable**: it is never overwritten, so accuracy is
always measured against what procurement actually saw. Each issuance is saved
to `backend/issued_forecasts/<issue_date>.json` and committed to this repo.

---

## 2. Quick start — using the dashboard

1. Open the dashboard and pick a **delivery date**.
2. The city cards show the total forecast per city and its status:
   - **issued <date>** — the frozen nightly forecast.
   - **issued · no subscription data** — issued without the subscription query
     (see [degraded issuance](#degraded-issuance)).
   - **locks <date>** / **draft** — not issued yet; a live preview that can
     still change.
3. Click a city card to filter the product table to that city.
4. **Plan up to** is the P80 quantity: actual demand stayed at or below it on
   about 80% of past days. Use it as the upper planning bound.
5. **Copy** puts a summary on the clipboard ready for Google Chat;
   **Download CSV** exports the table.
6. For past dates, once sales are complete, each row shows **actual**,
   **difference** and **error %** against the issued forecast.
7. The **Trends** tab shows sales history and forecast vs actual over time.

---

## 3. How a forecast is made

```
forecast = confirmed subscriptions
         + buy-once orders already placed
         + max(0, model total − confirmed subscriptions − buy-once placed)
```

- **Model total** — a LightGBM model's prediction of total demand, learned from
  sales history (Query 3269) and started from the latest sales (Query 3101).
  It sets the level of the forecast; the subscription and buy-once parts
  only raise a product where customers have already committed to more.
- **Confirmed subscriptions** (Query 3085) — subscription quantity backed by a
  wallet balance. It is a **floor**: if customers have already committed to
  more than the model predicts, the forecast is raised to match.
- **Buy-once placed** (Query 3086) — one-time orders created before the
  22:05 cutoff of the issue day.
- **Unconfirmed subscriptions** (low or unknown wallet) are shown on the
  dashboard for information but are not added as a floor.

Other rules applied on top of the model:

| Rule | What it does |
|---|---|
| Festival guardrail | Applies a learned uplift/downshift on festival days for the affected city only ([section 8](#8-festivals)) |
| Discontinued products | A product with no sales on any of its last 28 days gets a model estimate of 0 |
| New products | Products newer than the models (e.g. High Protein Toned Milk) use a same-weekday baseline until a retrained model covers them |
| P80 "plan up to" | Forecast × a per-city/product uplift from `backend/ml_models/p80_uplift.csv` |

---

## 4. The nightly issuance

`scripts/issue_daily_forecasts.py`, run by `.github/workflows/daily-issuance.yml`:

1. Waits until the **22:05 IST** cutoff (buy-once orders up to then count).
2. For each target date, fetches subscriptions (3085), buy-once (3086) and
   recent sales (3101) from Redash.
3. Validates the inputs: every city present, sales complete through yesterday,
   no duplicate rows, minimum product coverage.
4. Builds the forecast, validates it again (no zero/negative rows, all cities),
   saves it to the history database and writes the ledger JSON.
5. Commits `backend/issued_forecasts/<issue_date>.json`.
6. Then checks recent accuracy, refreshes the sales history (3269) and checks
   the sales data for gaps. Problems are posted to Google Chat.

**All or nothing:** either every city is issued or nothing is, so a partial
forecast never reaches procurement. If an issuance already exists for the day,
the run does nothing.

**Late runs:** GitHub can start scheduled runs late. A run that starts before
12:00 IST still issues the previous evening's forecast (it uses the same
22:05 cutoff and only sales completed before the issue date).

### Degraded issuance

If the subscription query fails or takes longer than
`SUBSCRIPTION_ISSUANCE_TIMEOUT_MINUTES` (10 in the workflow), the run issues
**model total + buy-once** without the subscription floor instead of issuing
nothing. The run is marked `degraded: true` with the reason in the ledger, the
dashboard shows "no subscription data" and Google Chat gets an alert. Set
`ALLOW_DEGRADED_ISSUANCE=0` to require subscriptions.

---

## 5. System architecture

```
                 Redash (analytics.sidsfarm.in)
     3085 subscriptions · 3086 buy-once · 3101 recent sales
     3269 training history · 3114 / 1968 actual sales
                            │
          ┌─────────────────┴──────────────────┐
          │                                    │
GitHub Actions (nightly)               Render: forecast-backend
scripts/issue_daily_forecasts.py       FastAPI (backend/main.py)
  → backend/issued_forecasts/*.json      loads models + ledgers at start
  → committed to main ─────────────────→ auto-deploys from main
                                               │
                                       Render: forecast-dashboard
                                       React/Vite (frontend/)
```

- **Backend** — `backend/main.py` (FastAPI). Loads the models in
  `backend/ml_models/` and imports every ledger JSON into a local SQLite history
  (`forecast_history.db`, not committed) at startup.
- **Frontend** — `frontend/` (React + Vite), a static site calling the API.
- **Nightly jobs** — GitHub Actions, because nothing runs on a laptop at night.
- **Deploy** — `render.yaml` defines both Render services; they auto-deploy on
  every push to `main`.

### API

| Endpoint | Purpose |
|---|---|
| `GET /health` | Status, query IDs, training-data freshness |
| `GET /api/status` | Redash health, query IDs and today's issuance status |
| `GET /api/operational_forecast?target_date=YYYY-MM-DD` | The dashboard view: issued rows (or live preview) plus actuals when available |
| `GET /api/export/operational_forecast.csv` | Same as CSV |
| `GET /api/export/milk_city_forecast.csv` | City/product export |
| `GET /api/export/accuracy_report.csv` | Forecast vs actual over a date range |
| `GET /api/trends`, `GET /api/forecast_trend` | Trends tab data |
| `GET /api/forecast_day`, `GET /api/forecast_raw` | Day-level breakdown and raw model output |
| `GET /api/debug/components`, `GET /api/debug/model_features` | Model inputs and lag sources (debugging) |
| `POST /api/admin/run_daily_pipeline` | Run the issuance from an external scheduler (needs `ADMIN_TOKEN`) |

---

## 6. Data sources (Redash queries)

SQL lives in `redash_queries/`; the saved Redash queries must match these files.

| Query | File | Used for | Typical run time |
|---|---|---|---|
| 3085 | `subscription_forecast.sql` | Subscription floor for the target date | ~1.4 s |
| 3086 | `known_buy_once.sql` | Buy-once orders placed before the cutoff | ~0.2 s |
| 3101 | `recent_final_total_actuals.sql` | Last 90 days of sales (model starting point) | ~36 s |
| 3269 | `procurement_final_total_training.sql` | Sales history for training and the nightly refresh | ~1–2 s (7 days) |
| 3114 | (Redash only) | Actual sales for dashboard comparison | < 1 s |
| 1968 | (Redash only) | The team's official sales report; the target definition all queries match | ~5–8 s |

Rules every query follows:

- **Target = gross quantity across all order statuses, by delivery date**,
  matching Query 1968.
- Product names are normalised to the 8 products above (e.g. `cow_milk`,
  `Cow Milk` → Cow Milk); cities to `HYD`/`BLR`/`PNQ`/`VGA`
  (`Bengaluru`, `cam` → BLR).
- Query 3086 applies the 22:05 IST cutoff to `created_at`, so a later preview
  never includes orders placed after the procurement decision.
- For 3085, only `confirmed_qty` is used as the floor; `expected_qty`,
  `at_risk_qty` and `wallet_unknown_qty` are diagnostics
  (`expected = confirmed + at_risk + wallet_unknown`).
- 3085 counts a subscription only if the customer received milk in the 10
  days ending 3 days before the target (`recently_delivered`), or the
  subscription started in that window, and the customer is not on
  `payments_hold`. Thousands of subscriptions stay `active` after deliveries
  stop; without this filter (25 Nov – 18 Dec 2026) HYD + BLR showed ~82k
  packets a day against ~52.6k delivered. With it, `expected_qty` runs about
  10–15% above delivered subscriptions (normal day-to-day skipping).
- Subscription quantity: `start_day_qty` is 0 for most rows, so the query
  falls back to the quantity in the `data` JSON.

> Redash is being retired; the data team is moving these queries to BigQuery
> with the same output columns.

---

## 7. Models

Live models are listed with checksums in `backend/ml_models/model_registry.json`
(`python scripts/model_registry.py show`). The test suite fails if a live
`.pkl` does not match the registry.

| File | What it is | Trained through |
|---|---|---|
| `hyd_d2_direct.pkl` | **Issues HYD.** True D-2 model, all products (uses sales through T-3 only) | 2026-12-17 |
| `blr_d3_direct.pkl` | **Issues BLR.** True D-3 model, all products (uses sales through T-4 only) | 2026-12-17 |
| `lgbm_model.pkl` | Recursive fallback, all cities: dashboard previews further ahead than D-2/D-3, PNQ/VGA | 2026-09-08 |
| `lgbm_model_hyd.pkl` | Recursive fallback for HYD previews | 2026-09-08 |

The two direct models produce every issued HYD and BLR number. They see
exactly the information available at issue time and are trained scale-free
(`--relative-features`: inputs divided by each product's 28-day average), so a
level shift in demand does not need a retrain to be picked up. Features:
same-weekday lags, rolling means, trend, day/week/month and festival flags.
Each model's holdout metrics are in its `*_metrics.json` and `*_backtest.csv`.

On 18 Dec 2026 the separate HYD "focus" model (A2 Buffalo, Cow, Toned) was
merged into `hyd_d2_direct.pkl`: scored as issued on 15 Nov – 12 Dec, the
merged scale-free pair had 1.74% (HYD) and 3.84% (BLR) product error against
1.78% and 3.86% for the previous three models.

**Training data:** `data/raw/redash_exports/procurement_final_total_training.csv`
(Query 3269, from 2025-05-01) → `ml_pipeline/process_all_data.py` →
`fill_gaps.py` → `build_features.py` → `data/processed/training_*.csv`, copied
to `backend/ml_models/`. The nightly workflow refreshes this data (it does not
retrain).

---

## 8. Festivals

- `backend/ml_models/festival_list_2024_2026.csv` (and `festival_list_2027_draft.csv`)
  is a **city-scoped** calendar: a regional festival only affects its own city
  (Telangana → HYD, Karnataka → BLR, Andhra Pradesh → VGA, Maharashtra → PNQ;
  national festivals → all). Sources are official state holiday notifications.
- Uplifts are learned from past demand windows (`festival_period_occurrences.csv`,
  `data/processed/festival_uplift_recommendations.csv`); only strong, consistent
  effects are applied. Unknown effects are left at 0 rather than guessed.
- Multi-day holiday dips (Dussehra, Sankranti: HYD/BLR −15–25% for about a
  week) are applied only for the part the model has not seen yet: the target
  day's effect is divided by the average effect over the last 7 days of the
  model's inputs (`FESTIVAL_PERIOD_RELATIVE_ALPHA`, default 1; 0 = full
  effect). Applying the full effect counted the dip twice late in the window
  (Dussehra 2026, HYD −9% to −15% on 18–23 Oct). As issued 1 Oct – 17 Dec
  2026: festival weeks HYD 4.7% → 3.7%, BLR 6.6% → 6.2%; normal days unchanged.
- Christmas and New Year dips are applied from 4% instead of 12%
  (`FESTIVAL_HOLIDAY_SEASON_MIN_EFFECT`; set 0.12 to turn this off). The
  stretch is ten days of moderate dips (2025: BLR −4% to −9% a day before
  Christmas, HYD −9% to −13% on 25–28 Dec) that the 12% bar skipped; BLR on
  21 Dec 2026 was 7% over. One past occurrence only, so it is not backtested;
  compare with actuals in January.
- `scripts/audit_festival_calendar.py` runs in CI and before every issuance and
  fails if the next 45 days have missing or invalid entries.
- Before December each year, add next year's calendar from official notices
  and recheck moon-sighting holidays when states announce date changes.

---

## 9. Accuracy and quality checks

- **Accuracy is measured only against issued forecasts**, never against a
  preview made later with more information.
- Error metric: **WAPE** = Σ|forecast − actual| / Σ actual.
- Typical normal-day error as issued: HYD ~2%, BLR ~1.5–4%.
- `scripts/check_forecast_accuracy.py` (nightly) alerts Google Chat when a
  city's recent error exceeds HYD 5% / BLR 7%.
- `scripts/check_data_quality.py` (nightly) flags renamed products and missing
  sales days, which would otherwise read as zero sales.
- Promotion gate for a new model (`scripts/evaluate_official_forecasts.py`):
  at least 28 completed days for every city/product, ≤ 4% city WAPE and ≤ 8%
  product WAPE, and better than the live model as issued.

---

## 10. Automation schedule

| Workflow | When (IST) | What |
|---|---|---|
| `daily-issuance.yml` | 22:05, with retries 22:50, 23:35, 01:35 | Issue the forecast, then accuracy check, sales refresh, data check |
| `weekly-maintenance.yml` | Sunday 11:00 | Refresh training data and actuals, rebuild festival profiles, accuracy report |
| `monthly-retrain-check.yml` | 15th, 11:00 | Train challenger models and compare them with the live ones (no automatic promotion) |
| `ci.yml` | Every push / PR | Tests, festival calendar audit, dashboard lint and build |

To issue manually: GitHub → **Actions → Daily forecast issuance → Run
workflow** (use this, not "Re-run" on an old run).

---

## 11. Settings

Backend environment variables (`backend/.env` locally; Render and GitHub
secrets in production). See `backend/.env.example`.

| Variable | Purpose | Default |
|---|---|---|
| `REDASH_BASE_URL` | Redash server | `https://analytics.sidsfarm.in` |
| `QUERY_API_KEY` | Redash API key (secret) | — |
| `SUBSCRIPTION_QUERY_ID` / `KNOWN_BUY_ONCE_QUERY_ID` / `RECENT_ACTUALS_QUERY_ID` | 3085 / 3086 / 3101 | — |
| `SELECTED_ACTUALS_QUERY_ID` | Actual sales for comparison | 3114 |
| `PROCUREMENT_TRAINING_QUERY_ID` | Training history | 3269 |
| `FORECAST_CITIES` | Cities to forecast | `HYD,BLR` |
| `SUBSCRIPTION_ISSUANCE_TIMEOUT_MINUTES` | Wait for 3085 before degraded issuance (0 = skip 3085) | 40 (workflow: 10) |
| `ALLOW_DEGRADED_ISSUANCE` | `0` = never issue without subscriptions | `1` |
| `REDASH_JOB_POLL_ATTEMPTS`, `REDASH_JOB_POLL_INTERVAL_SECONDS` | How long to wait for a Redash job | 300 polls, 3 s apart |
| `REDASH_TRANSIENT_RETRIES` | Retries on replica cancellations during issuance | 3 |
| `ADMIN_TOKEN` | Protects admin and debug endpoints (secret) | — |
| `CORS_ORIGINS` | Allowed dashboard origins | localhost |
| `GOOGLE_CHAT_WEBHOOK_URL` | Alerts (GitHub secret) | — |

Frontend: `VITE_API_URL` — backend URL.

---

## 12. Running it locally

```powershell
# Backend (Python 3.12)
cd backend
python -m venv venv
venv\Scripts\pip install -r requirements.txt
copy .env.example .env        # then fill in QUERY_API_KEY
venv\Scripts\uvicorn main:app --reload --port 8000
# check: http://localhost:8000/health

# Frontend
cd frontend
npm install
npm run dev                   # http://localhost:5173

# Tests (from the repo root)
backend\venv\Scripts\python -m unittest discover -s tests
```

---

## 13. Operations

### Issue a forecast by hand
```powershell
backend\venv\Scripts\python scripts\issue_daily_forecasts.py --export-ledger
```
Before 22:05 it refuses unless `--allow-early` is passed (that would miss
orders placed later in the evening).

### Retraining and promoting models
Training never replaces a live model: scripts write to
`backend/ml_models/candidates/` (git-ignored).

1. Refresh data: `python scripts\refresh_training_data.py`
2. Train candidates, e.g.
   `python ml_pipeline\train_city_direct.py --city HYD --lead-days 2 --relative-features`
   and `--city BLR --lead-days 3 --relative-features`
   (the recursive fallbacks: `train_general_lgbm.py`, `train_hyd_lgbm.py`).
3. Backtest candidates and live models **as issued**:
   `FORECAST_MODEL_ARTIFACT_DIR=backend/ml_models/candidates python scripts/backtest_as_issued.py --start ... --end ... --output-dir reports/candidate`
   and the same without the variable for the live models.
4. If the candidates pass the gate in [section 9](#9-accuracy-and-quality-checks):
   `python scripts\model_registry.py promote --note "<backtest numbers>"`,
   then commit `backend/ml_models/`.

`monthly-retrain-check.yml` runs steps 1–3 automatically and reports whether
promotion is worth reviewing.

### Bring Pune and Vijayawada back
Set `FORECAST_CITIES=HYD,BLR,PNQ,VGA` in the workflow and on Render. Check
first that Query 3085's PNQ subscription quantities are in line with actual
sales (in December 2026 they were about 1.5× sales, before the
recent-delivery filter was added).

### Update a Redash query
Edit the file in `redash_queries/`, run the tests, update the saved query in
Redash, run it for a recent date and compare with the previous output.
Check the plan with `EXPLAIN` if it is slow.

---

## 14. Troubleshooting and FAQ

**No forecast was issued last night.**
Open GitHub → Actions → Daily forecast issuance and read the failed run. The
retries at 22:50, 23:35 and 01:35 usually recover. If all failed, fix the
cause and use **Run workflow** before 12:00 IST.

**The dashboard says "no subscription data".**
Query 3085 failed or timed out, so the forecast was issued from the model and
buy-once orders only. Numbers are still usable; check Redash.

**Redash error "canceling statement due to conflict with recovery".**
Redash reads a replica that cancels long queries. The issuance retries these
automatically. If a query is regularly slow, check it with `EXPLAIN` — this is
how 3085 went from 1–2 hours to ~1.4 s.

**A product suddenly forecasts 0.**
Either it had no sales for 28 days (discontinued rule) or its name changed in
the source data; `check_data_quality.py` flags renames. Add the new name to the
product mapping in the SQL files and `backend/main.py`.

**The dashboard is slow to open.**
The free Render plan sleeps after inactivity; the first request takes about a
minute.

---

## 15. Repository layout

```
.github/workflows/     Nightly issuance, weekly maintenance, monthly retrain check, CI
backend/               FastAPI app (main.py) and helpers
backend/ml_models/     Live models, registry, festival calendars, training data copies
backend/issued_forecasts/  One immutable JSON per issued day
data/raw/              Source exports from Redash (training history, festival windows)
data/processed/        Pipeline outputs (training_*.csv, final_actuals.csv, festival uplifts)
data/official/         Two legacy issued forecasts (Jul/Aug 2026) from before the ledger
frontend/              React/Vite dashboard
ml_pipeline/           Data processing, features and model training
redash_queries/        SQL for every Redash query the system uses
scripts/               Issuance, refresh, accuracy, backtest and registry commands
tests/                 Unit tests (python -m unittest discover -s tests)
render.yaml            Render deployment for backend and dashboard
```
