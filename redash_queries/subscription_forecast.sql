    WITH target AS (
        SELECT '{{target_date}}'::date AS target_date
    ),

    customer_holidays AS (
        SELECT DISTINCT ch.cust_id
        FROM customer_holiday ch
        CROSS JOIN target t
        WHERE ch.is_deleted = false
        AND (ch.valid_from IS NULL OR ch.valid_from::date <= t.target_date)
        AND (ch.valid_upto IS NULL OR ch.valid_upto::date >= t.target_date)
    ),

    -- Customers who actually received milk in the 10 days ending 3 days
    -- before the target (the data the nightly D-2/D-3 run has). Thousands of
    -- subscriptions stay 'active' after deliveries stop, and nothing on the
    -- subscription row tells them apart; only the delivery records do.
    recently_delivered AS (
        SELECT DISTINCT f.customer_id
        FROM d2c_order_newfact f
        -- Literal dates (not target.target_date) so the delivery_date index
        -- is used; through the CTE the planner scans all ~12M rows (31 s).
        WHERE f.delivery_date >= '{{target_date}}'::date - 12
        AND f.delivery_date < '{{target_date}}'::date - 2
        AND COALESCE(f.order_volume, 0) > 0
    ),

    subscription_base AS (
        SELECT
            t.target_date,
            s.cust_id AS customer_id,
            s.shipping_address_id,
            s.variant_id,
            LOWER(TRIM(COALESCE(s.subscription_type, ''))) AS subscription_type,
            CASE
                WHEN LOWER(TRIM(COALESCE(s.subscription_type, ''))) = 'daily'
                    OR COALESCE(s.is_daily, false) = true
                    THEN COALESCE(
                        NULLIF(s.start_day_qty::numeric, 0),
                        NULLIF(s.data->>'quantity', '')::numeric,
                        NULLIF(s.data->>'start_day_qty', '')::numeric,
                        0
                    )

                WHEN LOWER(TRIM(COALESCE(s.subscription_type, ''))) = 'alternate'
                    OR COALESCE(s.is_alt_day_sub, false) = true
                    THEN CASE
                        WHEN COALESCE(s.valid_from, s.start_date) IS NULL
                            THEN 0
                        WHEN (
                            t.target_date - COALESCE(s.valid_from, s.start_date)::date
                        ) % 2 = 0
                            THEN COALESCE(
                                NULLIF(s.start_day_qty::numeric, 0),
                                NULLIF(s.data->>'start_day_qty', '')::numeric,
                                NULLIF(s.data->>'start_date_qty', '')::numeric,
                                0
                            )
                        ELSE COALESCE(
                            NULLIF(s.next_day_qty::numeric, 0),
                            NULLIF(s.data->>'next_day_qty', '')::numeric,
                            0
                        )
                    END

                WHEN LOWER(TRIM(COALESCE(s.subscription_type, ''))) = 'custom'
                    THEN CASE EXTRACT(DOW FROM t.target_date)::int
                        WHEN 0 THEN COALESCE(NULLIF(s.sun::numeric, 0), NULLIF(s.data->>'sun', '')::numeric, NULLIF(s.data->>'SUN', '')::numeric, 0)
                        WHEN 1 THEN COALESCE(NULLIF(s.mon::numeric, 0), NULLIF(s.data->>'mon', '')::numeric, NULLIF(s.data->>'MON', '')::numeric, 0)
                        WHEN 2 THEN COALESCE(NULLIF(s.tue::numeric, 0), NULLIF(s.data->>'tue', '')::numeric, NULLIF(s.data->>'TUE', '')::numeric, 0)
                        WHEN 3 THEN COALESCE(NULLIF(s.wed::numeric, 0), NULLIF(s.data->>'wed', '')::numeric, NULLIF(s.data->>'WED', '')::numeric, 0)
                        WHEN 4 THEN COALESCE(NULLIF(s.thu::numeric, 0), NULLIF(s.data->>'thu', '')::numeric, NULLIF(s.data->>'THU', '')::numeric, 0)
                        WHEN 5 THEN COALESCE(NULLIF(s.fri::numeric, 0), NULLIF(s.data->>'fri', '')::numeric, NULLIF(s.data->>'FRI', '')::numeric, 0)
                        WHEN 6 THEN COALESCE(NULLIF(s.sat::numeric, 0), NULLIF(s.data->>'sat', '')::numeric, NULLIF(s.data->>'SAT', '')::numeric, 0)
                    END

                ELSE 0
            END AS qty
        FROM subscription s
        CROSS JOIN target t
        LEFT JOIN customer_holidays ch
            ON ch.cust_id = s.cust_id
        LEFT JOIN recently_delivered rd
            ON rd.customer_id = s.cust_id
        WHERE LOWER(TRIM(COALESCE(s.subscription_status, ''))) = 'active'
        AND ch.cust_id IS NULL
        -- Live customer, or a subscription started/resumed in the same window.
        AND (
                rd.customer_id IS NOT NULL
                OR COALESCE(s.valid_from, s.start_date, s.created_at)::date >= t.target_date - 12
            )
        AND NOT (
                (
                    (s.pause_start_date IS NOT NULL OR s.pause_end_date IS NOT NULL)
                    AND (s.pause_start_date IS NULL OR s.pause_start_date::date <= t.target_date)
                    AND (s.pause_end_date IS NULL OR s.pause_end_date::date >= t.target_date)
                )
                OR (
                    COALESCE(s.is_paused, false) = true
                    AND s.pause_start_date IS NULL
                    AND s.pause_end_date IS NULL
                )
            )
        AND (
                COALESCE(s.valid_from, s.start_date) IS NULL
                OR COALESCE(s.valid_from, s.start_date)::date <= t.target_date
            )
        AND (
                s.valid_upto IS NULL
                OR s.valid_upto::date >= t.target_date
            )
    ),

    subscription_orders AS (
        SELECT *
        FROM subscription_base
        WHERE qty > 0
    ),

    operational_variants AS (
        SELECT
            pv.id AS variant_id,
            pv.price_override_amount,
            CASE
                WHEN LOWER(TRIM(REPLACE(pp.name, E'\t', ''))) IN (
                    'double toned a2 buffalo milk',
                    'a2 buffalo milk double toned',
                    'double toned milk', 'double toned buffalo milk'
                )
                    THEN 'Double Toned A2 Buffalo Milk'
                WHEN LOWER(TRIM(REPLACE(pp.name, E'\t', ''))) IN ('a2 buffalo milk', 'buffalo_milk', 'buffalo milk')
                    THEN 'A2 Buffalo Milk'
                WHEN LOWER(TRIM(REPLACE(pp.name, E'\t', ''))) IN ('cow_milk', 'cow milk')
                    THEN 'Cow Milk'
                WHEN LOWER(TRIM(REPLACE(pp.name, E'\t', ''))) IN ('a2 desi cow milk', 'a2 cow milk', 'desi cow milk')
                    THEN 'A2 Desi Cow Milk'
                WHEN LOWER(TRIM(REPLACE(pp.name, E'\t', ''))) IN ('skim_milk', 'skim milk')
                    THEN 'Skim Milk'
                WHEN LOWER(TRIM(REPLACE(pp.name, E'\t', ''))) IN ('toned_milk', 'toned milk')
                    THEN 'Toned Milk'
                WHEN LOWER(TRIM(REPLACE(pp.name, E'\t', ''))) = 'curd'
                    THEN 'Curd'
                WHEN LOWER(TRIM(REPLACE(pp.name, E'\t', ''))) = 'high protein toned milk'
                    THEN 'High Protein Toned Milk'
            END AS product_name
        FROM product_productvariant pv
        JOIN product_product pp
            ON pp.id = pv.product_id
        WHERE LOWER(TRIM(REPLACE(pp.name, E'\t', ''))) IN (
            'double toned a2 buffalo milk',
            'a2 buffalo milk double toned',
            'double toned milk', 'double toned buffalo milk',
            'a2 buffalo milk',
            'buffalo_milk',
            'buffalo milk',
            'cow_milk',
            'cow milk',
            'a2 desi cow milk',
            'a2 cow milk',
            'desi cow milk',
            'skim_milk',
            'skim milk',
            'toned_milk',
            'toned milk',
            'curd',
            'high protein toned milk'
        )
    ),

    relevant_customers AS (
        SELECT DISTINCT so.customer_id
        FROM subscription_orders so
        JOIN operational_variants ov
            ON ov.variant_id = so.variant_id
    ),

    latest_customer_address AS (
        SELECT DISTINCT ON (ca.cust_id)
            ca.cust_id,
            ca.city_cd
        FROM customer_address ca
        JOIN relevant_customers rc
            ON rc.customer_id = ca.cust_id
        WHERE ca.is_active = true
        ORDER BY ca.cust_id, ca.updated_at DESC NULLS LAST, ca.id DESC
    ),

    row_level AS (
        SELECT
            so.customer_id,
            so.subscription_type,
            so.qty,
            (ov.price_override_amount IS NULL) AS missing_price_flag,
            so.qty * COALESCE(ov.price_override_amount, 0) AS row_value,
            CASE
                WHEN UPPER(TRIM(COALESCE(ship_ca.city_cd, ca.city_cd, ''))) IN ('HYD', 'HYDERABAD')
                    THEN 'HYD'
                WHEN UPPER(TRIM(COALESCE(ship_ca.city_cd, ca.city_cd, ''))) IN ('VGA', 'VIJAYAWADA')
                    THEN 'VGA'
                WHEN UPPER(TRIM(COALESCE(ship_ca.city_cd, ca.city_cd, ''))) IN ('BLR', 'BANGALORE', 'BENGALURU', 'CAM')
                    THEN 'BLR'
                WHEN UPPER(TRIM(COALESCE(ship_ca.city_cd, ca.city_cd, ''))) IN ('PNQ', 'PUNE')
                    THEN 'PNQ'
                ELSE 'UNKNOWN'
            END AS city_cd,
            ov.product_name,
            c.id AS wallet_customer_id,
            c.wallet_type,
            c.current_balance
        FROM subscription_orders so
        JOIN operational_variants ov
            ON ov.variant_id = so.variant_id
        LEFT JOIN customer_address ship_ca
            ON ship_ca.id = so.shipping_address_id
        LEFT JOIN latest_customer_address ca
            ON ca.cust_id = so.customer_id
        LEFT JOIN customers c
            ON c.id = so.customer_id
        -- Orders are not created for customers on payment hold.
        WHERE c.payments_hold IS NOT TRUE
    ),

    -- One pass instead of re-joining row_level to a per-customer summary:
    -- the planner under-estimates row_level (~49 rows) and ran that join as
    -- a nested loop (every row against every customer).
    with_wallet AS (
        SELECT
            r.*,
            SUM(r.row_value) OVER (PARTITION BY r.customer_id) AS total_order_value,
            BOOL_OR(r.missing_price_flag) OVER (PARTITION BY r.customer_id) AS has_missing_price
        FROM row_level r
    ),

    classified AS (
        SELECT
            w.customer_id,
            w.qty,
            w.city_cd,
            w.product_name,
            CASE
                WHEN w.wallet_customer_id IS NULL
                THEN 'unknown'
                WHEN LOWER(COALESCE(w.wallet_type, '')) LIKE '%prepaid%'
                AND (w.has_missing_price OR w.current_balance IS NULL)
                THEN 'unknown'
                WHEN LOWER(COALESCE(w.wallet_type, '')) LIKE '%prepaid%'
                AND w.total_order_value > COALESCE(w.current_balance, 0)
                THEN 'at_risk'
                ELSE 'confirmed'
            END AS wallet_status
        FROM with_wallet w
    )

    SELECT
        t.target_date,
        r.city_cd,
        r.product_name,
        SUM(CASE WHEN r.wallet_status = 'confirmed' THEN r.qty ELSE 0 END) AS confirmed_qty,
        SUM(r.qty) AS expected_qty,
        SUM(CASE WHEN r.wallet_status = 'at_risk' THEN r.qty ELSE 0 END) AS at_risk_qty,
        SUM(CASE WHEN r.wallet_status = 'unknown' THEN r.qty ELSE 0 END) AS wallet_unknown_qty,
        COUNT(DISTINCT CASE WHEN r.wallet_status = 'confirmed' THEN r.customer_id END) AS confirmed_orders,
        COUNT(DISTINCT CASE WHEN r.wallet_status = 'unknown' THEN r.customer_id END) AS wallet_unknown_orders,
        COUNT(DISTINCT r.customer_id) AS total_orders
    FROM classified r
    CROSS JOIN target t
    WHERE r.city_cd IN ('HYD', 'VGA', 'BLR', 'PNQ')
    AND r.product_name IN (
        'A2 Buffalo Milk',
        'A2 Desi Cow Milk',
        'Cow Milk',
        'Double Toned A2 Buffalo Milk',
        'Skim Milk',
        'Toned Milk',
        'Curd',
        'High Protein Toned Milk'
    )
    GROUP BY
        t.target_date,
        r.city_cd,
        r.product_name
    ORDER BY
        r.city_cd,
        confirmed_qty DESC;
