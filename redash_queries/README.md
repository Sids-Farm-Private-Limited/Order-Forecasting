# Redash queries

SQL for every Redash query the forecast uses. The saved queries in Redash must
match these files: editing a file here does not change Redash. After changing
one, update the saved query, run it for a recent date, compare with the
previous output and check its plan with `EXPLAIN` if it is slow.

| File | Query | Purpose | Run time (Dec 2026) |
|---|---:|---|---|
| `subscription_forecast.sql` | 3085 | Subscriptions due on the target date, by city and product, split by wallet status | ~1.4 s |
| `known_buy_once.sql` | 3086 | Buy-once orders for the target date created before the 22:05 IST cutoff (D-2 HYD/VGA, D-3 BLR/PNQ) | ~0.2 s |
| `recent_final_total_actuals.sql` | 3101 | Sales for the 90 days before the target date | ~36 s |
| `procurement_final_total_training.sql` | 3269 | Sales history for any date range (training and nightly refresh) | ~1–2 s for 7 days |
| `festival_demand_history.sql` | — | One festival window, for review | offline |
| `festival_demand_history_bulk.sql` | — | All curated festival windows, to estimate festival effects | offline |

Queries 3114 (dashboard actuals) and 1968 (the team's official sales report)
exist only in Redash. All sales queries use 1968's definition: gross quantity
across all order statuses, by delivery date.

## Query 3085 notes

- The forecast floor is `confirmed_qty` (wallet-backed). `expected_qty`,
  `at_risk_qty` and `wallet_unknown_qty` are diagnostics; for every row
  `expected_qty = confirmed_qty + at_risk_qty + wallet_unknown_qty`.
- When a quantity column is 0, the quantity is read from the `data` JSON
  (`NULLIF(column, 0)` fallback).
- The wallet total per customer is a window function. The earlier version
  joined each subscription row to a per-customer summary; the planner ran that
  as a nested loop and the query took 1–2 hours (rewritten 18 Dec 2026).
- Known issue: PNQ `confirmed_qty` was about 1.5× actual sales in December
  2026. Check before forecasting PNQ again.

## Environment mapping

```env
SUBSCRIPTION_QUERY_ID=3085
KNOWN_BUY_ONCE_QUERY_ID=3086
RECENT_ACTUALS_QUERY_ID=3101
SELECTED_ACTUALS_QUERY_ID=3114
PROCUREMENT_TRAINING_QUERY_ID=3269
```
