import unittest
from unittest.mock import patch

import pandas as pd

from backend import main


class FestivalPeriodTests(unittest.TestCase):
    def tearDown(self):
        main._festival_period_profile_cache.clear()

    def test_holiday_week_lowers_hyd_and_blr(self):
        # Dussehra 2026 week: learned from Dussehra 2025, when HYD/BLR fell 15-25%.
        for city in ("HYD", "BLR"):
            effect, festival, _ = main._festival_period_effect(city, pd.Timestamp("2026-10-18"))
            self.assertLess(effect, -0.10, city)
            self.assertIsNotNone(festival)

    def test_christmas_holiday_dips_below_the_usual_bar_are_applied(self):
        # HYD's 2025 Christmas dip (9-13% a day) and BLR's pre-Christmas slide
        # (4-9% a day) are both under the 12% bar used for other festivals.
        self.assertLess(main._festival_period_effect("HYD", pd.Timestamp("2026-12-26"))[0], -0.05)
        self.assertLess(main._festival_period_effect("BLR", pd.Timestamp("2026-12-21"))[0], -0.03)

    def test_holiday_season_never_adds_a_small_lift(self):
        # BLR's profile is +4% eleven days before Christmas: noise, not applied.
        for day in pd.date_range("2026-12-13", "2027-01-08"):
            for city in ("HYD", "BLR"):
                self.assertLessEqual(main._festival_period_effect(city, day)[0], 0.0, (city, day))

    def test_holiday_season_bar_can_be_restored(self):
        with patch.object(main, "FESTIVAL_HOLIDAY_SEASON_MIN_EFFECT", main.FESTIVAL_PERIOD_MIN_EFFECT):
            self.assertEqual(main._festival_period_effect("HYD", pd.Timestamp("2026-12-26"))[0], 0.0)

    def test_ordinary_day_is_untouched(self):
        for city in main.FORECAST_LEAD_DAYS:
            self.assertEqual(main._festival_period_effect(city, pd.Timestamp("2026-07-08"))[0], 0.0)

    def test_effect_is_bounded(self):
        for city in main.FORECAST_LEAD_DAYS:
            for day in pd.date_range("2026-10-01", "2027-01-31"):
                self.assertLessEqual(abs(main._festival_period_effect(city, day)[0]),
                                     main.FESTIVAL_PERIOD_MAX_EFFECT)

    def test_as_of_cutoff_hides_unfinished_occurrences(self):
        # Before Dussehra 2025's window and baseline had completed, nothing
        # can be learned about it, so the 2026 holiday week is not adjusted.
        token = main._HISTORY_AS_OF.set(pd.Timestamp("2025-11-01"))
        try:
            effect, _, _ = main._festival_period_effect("HYD", pd.Timestamp("2026-10-18"))
        finally:
            main._HISTORY_AS_OF.reset(token)
        self.assertEqual(effect, 0.0)

    def test_one_day_spike_is_kept(self):
        # Ganesh Chaturthi 2026 as issued (D-2): HYD jumped 22% on Ganesh 2025.
        token = main._HISTORY_AS_OF.set(pd.Timestamp("2026-09-11"))
        try:
            effect, festival, offset = main._festival_period_effect("HYD", pd.Timestamp("2026-09-14"))
            day_after, _, _ = main._festival_period_effect("HYD", pd.Timestamp("2026-09-16"))
        finally:
            main._HISTORY_AS_OF.reset(token)
        self.assertGreater(effect, 0.12)
        self.assertEqual((festival, offset), ("Ganesh Chaturthi", 0))
        self.assertEqual(day_after, 0.0)

    def test_guardrail_reports_the_period_adjustment(self):
        adjusted, name, factor, _ = main._apply_festival_guardrail(
            10000, "HYD", "A2 Buffalo Milk", pd.Timestamp("2026-10-18"), {}
        )
        self.assertIn("(period)", name)
        self.assertLess(factor, 1.0)
        self.assertEqual(adjusted, round(10000 * factor))


if __name__ == "__main__":
    unittest.main()


class RelativeFestivalEffectTests(unittest.TestCase):
    """The period effect must not be applied again to a dip the model already saw."""

    def _factor(self, target_effect, recent_effects, alpha=1.0):
        def effect(city, dt):
            day = pd.Timestamp(dt).normalize()
            if day == pd.Timestamp("2026-10-22"):
                return target_effect, "Dussehra / Vijayadashami", 2
            return recent_effects.get(day, 0.0), None, 0
        with patch.object(main, "_festival_period_effect", side_effect=effect), \
                patch.object(main, "FESTIVAL_PERIOD_RELATIVE_ALPHA", alpha), \
                patch.object(main, "_festival_guardrail_lookup", {}):
            return main._apply_festival_guardrail(1000, "HYD", "Cow Milk", pd.Timestamp("2026-10-22"), {})

    def test_dip_already_in_the_models_inputs_is_not_cut_twice(self):
        # HYD D-2: inputs end 19 Oct; the 7 days to 19 Oct were 20% down.
        recent = {pd.Timestamp("2026-10-19") - pd.Timedelta(days=i): -0.20 for i in range(7)}
        qty, _, factor, _ = self._factor(-0.20, recent)
        self.assertEqual(factor, 1.0)
        self.assertEqual(qty, 1000)

    def test_full_effect_when_the_inputs_are_clean(self):
        qty, _, factor, _ = self._factor(-0.20, {})
        self.assertEqual(factor, 0.8)
        self.assertEqual(qty, 800)

    def test_no_lift_outside_a_festival_window(self):
        recent = {pd.Timestamp("2026-10-19") - pd.Timedelta(days=i): -0.20 for i in range(7)}
        qty, _, factor, _ = self._factor(0.0, recent)
        self.assertEqual((qty, factor), (1000, 1.0))

    def test_alpha_zero_restores_the_full_effect(self):
        recent = {pd.Timestamp("2026-10-19") - pd.Timedelta(days=i): -0.20 for i in range(7)}
        _, _, factor, _ = self._factor(-0.20, recent, alpha=0.0)
        self.assertEqual(factor, 0.8)
