"""Issuance falls back to model + buy-once when Query 3085 is unavailable."""

import asyncio
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend import main  # noqa: E402


def _component(city="HYD", product="Cow Milk", qty=10):
    return pd.DataFrame([{
        "city_cd": city, "product_name": product, "daily_qty": qty, "daily_orders": 1,
    }])


def _recent(latest="2026-12-17", cities=("HYD", "VGA", "BLR", "PNQ")):
    return pd.DataFrame([
        {"target_date": latest, "city_cd": city, "product_name": "Cow Milk", "total_qty": 100}
        for city in cities
    ])


class FetchIssuanceSubscriptionTests(unittest.IsolatedAsyncioTestCase):
    async def test_success_returns_rows_and_no_reason(self):
        rows = _component()
        with patch.object(main, "fetch_subscription_df_async", new=AsyncMock(return_value=rows)):
            df, reason = await main._fetch_issuance_subscription("2026-12-20", True)
        self.assertIs(df, rows)
        self.assertIsNone(reason)

    async def test_query_failure_degrades(self):
        failing = AsyncMock(side_effect=RuntimeError("conflict with recovery"))
        with patch.object(main, "fetch_subscription_df_async", new=failing):
            df, reason = await main._fetch_issuance_subscription("2026-12-20", True)
        self.assertIsNone(df)
        self.assertIn("conflict with recovery", reason)

    async def test_slow_query_degrades_after_time_limit(self):
        async def never_finishes(*args, **kwargs):
            await asyncio.sleep(60)

        with patch.object(main, "fetch_subscription_df_async", new=never_finishes), \
                patch.object(main, "SUBSCRIPTION_ISSUANCE_TIMEOUT_MINUTES", 0.001):
            df, reason = await main._fetch_issuance_subscription("2026-12-20", True)
        self.assertIsNone(df)
        self.assertIn("did not finish", reason)

    async def test_zero_time_limit_skips_the_query_entirely(self):
        fetch = AsyncMock()
        with patch.object(main, "fetch_subscription_df_async", new=fetch), \
                patch.object(main, "SUBSCRIPTION_ISSUANCE_TIMEOUT_MINUTES", 0):
            df, reason = await main._fetch_issuance_subscription("2026-12-20", True)
        self.assertIsNone(df)
        self.assertIn("skipped", reason)
        fetch.assert_not_called()

    async def test_failure_raises_when_degraded_mode_is_off(self):
        failing = AsyncMock(side_effect=RuntimeError("boom"))
        with patch.object(main, "fetch_subscription_df_async", new=failing), \
                patch.object(main, "ALLOW_DEGRADED_ISSUANCE", False):
            with self.assertRaises(RuntimeError):
                await main._fetch_issuance_subscription("2026-12-20", True)


class ValidateDegradedInputsTests(unittest.TestCase):
    def _validate(self, subscription_available):
        return main._validate_issuance_inputs(
            target_date="2026-12-20",
            issue_date=pd.Timestamp("2026-12-18"),
            relevant_cities={"HYD"},
            subscription_df=main._empty_component_df(),
            known_df=_component(),
            recent_df=_recent(),
            subscription_available=subscription_available,
        )

    def test_empty_subscription_is_accepted_when_unavailable(self):
        self.assertFalse(self._validate(subscription_available=False).empty)

    def test_empty_subscription_is_rejected_normally(self):
        with self.assertRaises(RuntimeError):
            self._validate(subscription_available=True)


class DegradedIssuanceRunTests(unittest.IsolatedAsyncioTestCase):
    async def test_run_issues_once_without_retrying_3085_and_flags_metadata(self):
        subscription = AsyncMock(side_effect=RuntimeError("conflict with recovery"))
        record = MagicMock(return_value={"run_id": "r1"})
        built_with = []

        def build(dates, sub_df, known_df, recent_df):
            built_with.append(sub_df)
            return []

        frame = pd.DataFrame([{
            "city": "HYD", "product_name": "Cow Milk", "forecast_quantity": 100,
            "lead_time_days": 2, "subscription_qty": 0, "plan_up_to_qty": 110,
        }])
        with patch.object(main, "_issue_date_allowed", return_value=True), \
                patch.object(main, "issued_run_for_issue_date", return_value=None), \
                patch.object(main, "fetch_subscription_df_async", new=subscription), \
                patch.object(main, "fetch_known_buy_once_df_async",
                             new=AsyncMock(return_value=_component())), \
                patch.object(main, "fetch_recent_actuals_df_async",
                             new=AsyncMock(return_value=_recent())), \
                patch.object(main, "build_forecast_for_dates", side_effect=build), \
                patch.object(main, "_forecast_rows_to_operational_df", return_value=frame), \
                patch.object(main, "_validate_issued_forecast_frame"), \
                patch.object(main, "_training_data_freshness", return_value={}), \
                patch.object(main, "record_forecast_run", new=record):
            result = await main._issue_daily_operational_forecast_once("2026-12-18")

        # Two target dates (D-2 and D-3), but 3085 is tried only once.
        self.assertEqual(subscription.await_count, 1)
        self.assertEqual(len(built_with), 2)
        self.assertTrue(all(df.empty for df in built_with))
        self.assertTrue(result["degraded"])
        self.assertIn("conflict with recovery", result["degraded_reason"])
        metadata = record.call_args.kwargs["metadata"]
        self.assertTrue(metadata["degraded"])


class DegradedFlagTests(unittest.TestCase):
    def test_flag_is_read_from_run_metadata(self):
        values = pd.Series([
            json.dumps({"degraded": True}), json.dumps({"degraded": False}), "{}", None,
        ])
        self.assertEqual(main._run_is_degraded(values), [True, False, False, False])
        self.assertFalse(main._run_is_degraded(None))


if __name__ == "__main__":
    unittest.main()
