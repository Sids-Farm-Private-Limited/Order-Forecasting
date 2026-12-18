import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
QUERY = ROOT / "redash_queries" / "subscription_forecast.sql"


class SubscriptionQueryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sql = QUERY.read_text(encoding="utf-8").lower()

    def test_pause_filter_is_evaluated_for_target_date(self):
        self.assertNotIn("coalesce(s.is_paused, false) = false", self.sql)
        self.assertIn("s.pause_end_date::date >= t.target_date", self.sql)

    def test_missing_price_is_not_silently_wallet_confirmed(self):
        self.assertIn("wallet_unknown_qty", self.sql)
        self.assertIn("w.has_missing_price", self.sql)
        self.assertIn("w.current_balance is null", self.sql)
        self.assertIn("when w.wallet_customer_id is null", self.sql)

    def test_wallet_total_is_one_pass_not_a_self_join(self):
        # Re-joining row_level to a per-customer summary ran as a nested loop
        # (1-2 hours, often cancelled); the window version takes ~1.4 s.
        self.assertIn("over (partition by r.customer_id)", self.sql)
        self.assertNotIn("customer_total", self.sql)

    def test_only_customers_with_recent_deliveries_are_counted(self):
        # ~14,000 HYD/BLR subscriptions stay 'active' after deliveries stop;
        # without this filter the query counted ~82k packets vs ~52.6k delivered.
        self.assertIn("recently_delivered as", self.sql)
        self.assertIn("left join recently_delivered rd", self.sql)
        self.assertIn("rd.customer_id is not null", self.sql)
        self.assertIn("where c.payments_hold is not true", self.sql)

    def test_recent_delivery_window_uses_literal_dates_for_the_index(self):
        # Through the target CTE the planner scanned all of d2c_order_newfact.
        block = self.sql.split("recently_delivered as", 1)[1].split("),", 1)[0]
        self.assertIn("f.delivery_date >= '{{target_date}}'::date - 12", block)
        self.assertIn("f.delivery_date < '{{target_date}}'::date - 2", block)
        self.assertNotIn("cross join target", block)

    def test_start_date_is_used_when_valid_from_is_missing(self):
        self.assertIn("coalesce(s.valid_from, s.start_date)::date <= t.target_date", self.sql)

    def test_city_and_address_fallbacks_are_deterministic(self):
        self.assertIn("'blr', 'bangalore', 'bengaluru', 'cam'", self.sql)
        self.assertIn(
            "ca.updated_at desc nulls last, ca.id desc", self.sql
        )

    def test_latest_address_scan_is_limited_to_relevant_customers(self):
        self.assertIn("latest_customer_address as", self.sql)
        self.assertIn("join relevant_customers rc", self.sql)
        self.assertIn("on rc.customer_id = ca.cust_id", self.sql)

    def test_product_joins_are_limited_to_operational_variants(self):
        self.assertIn("operational_variants as", self.sql)
        self.assertIn("join operational_variants ov", self.sql)

    def test_query_is_scoped_to_operational_products(self):
        self.assertIn("'double toned a2 buffalo milk'", self.sql)
        self.assertIn("'double toned milk'", self.sql)

    def test_final_result_does_not_split_distinct_customers_by_subscription_type(self):
        final_select = self.sql.split("select", maxsplit=1)[-1]
        self.assertNotIn("r.subscription_type,", final_select)


if __name__ == "__main__":
    unittest.main()
