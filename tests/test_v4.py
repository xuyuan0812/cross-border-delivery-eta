from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import duckdb
import numpy as np
import pandas as pd

from f4.v2.calibration import (
    DRIFT_QUADRATURES,
    LagrangianCDFCalibrator,
    StochasticDriftCalibrator,
    ZERO_MEAN_SKEW_P,
    ZERO_MEAN_SKEW_Z,
    ZERO_MEAN_SYM_P,
    ZERO_MEAN_SYM_Z,
    estimate_causal_res_drift_vol,
    solve_parcel_lagrangian,
)
from f4.v2.features import (
    CITY_NUM_COLS,
    E3_LITE_NUM_COLS,
    PORT_TO_LM_NUM_COLS,
    V2Encoder,
    _agg_city_sql,
    _agg_sql,
)
from f4.v2.models import DecoupledQuantileModel, V4_QUANTILE_ALPHAS, fit_quantile_bundle
from scripts.run_v4_pipeline import _resolve_snapshot_asof


class V4CalibrationTests(unittest.TestCase):
    def test_zero_mean_unit_variance_quadratures(self):
        for name, (z, p) in [("sym0", (ZERO_MEAN_SYM_Z, ZERO_MEAN_SYM_P)), ("zskew0", (ZERO_MEAN_SKEW_Z, ZERO_MEAN_SKEW_P))]:
            self.assertIn(name, DRIFT_QUADRATURES)
            self.assertAlmostEqual(float(np.sum(p)), 1.0, places=8)
            self.assertAlmostEqual(float(np.dot(z, p)), 0.0, places=8)
            self.assertAlmostEqual(float(np.dot(z ** 2, p)), 1.0, places=6)

    def test_emp_start_d_escapes_80h_wall(self):
        rng = np.random.default_rng(42)
        n = 600
        g = np.full(n, "LSP_0003")
        e = np.full(n, 2.0)
        b = np.full(n, 100.0)
        # True residual shifted by +140h (well beyond the legacy +-92h wall around 0.0)
        y = b + 140.0 + rng.normal(0.0, 10.0, size=n)
        cal = StochasticDriftCalibrator(
            provider_shares={"LSP_0003": 0.10},
            drift_scale=1.0,
            drift_vol_map={"LSP_0003": 10.0},
            drift_mode="sym0",
            emp_start_d=True,
        ).fit(g, y, b, e)
        self.assertGreater(cal.offsets["LSP_0003"], 120.0)

    def test_scaled_lagrangian_grid_runs_and_respects_floor(self):
        rng = np.random.default_rng(7)
        n = 500
        g = np.where(np.arange(n) < 400, "LSP_0006", "LSP_0001")
        e = rng.uniform(1.0, 10.0, size=n)
        base_rem = rng.uniform(80.0, 160.0, size=n)
        spread = rng.uniform(20.0, 120.0, size=n)
        alphas = np.array(V4_QUANTILE_ALPHAS, dtype=np.float64)
        # Monotonic synthetic CDF knots
        cdf_total = e[:, None] + base_rem[:, None] + spread[:, None] * (alphas[None, :] - 0.5)
        y = e + base_rem + rng.normal(0.0, 25.0, size=n)
        y = np.maximum(y, e + 1.0)
        cal = LagrangianCDFCalibrator(
            provider_shares={"LSP_0006": 0.80, "LSP_0001": 0.20},
            drift_scale=1.0,
            drift_vol_map={"LSP_0006": 8.0, "LSP_0001": 12.0},
            drift_mode="sym0",
            scaled_grid=True,
            emp_start_d=True,
        ).fit(g, y, e + base_rem, alphas, cdf_total, e)
        pred = cal.predict(g, e + base_rem, alphas, cdf_total, e)
        self.assertTrue(np.isfinite(pred).all())
        self.assertTrue((pred >= e + 1e-6).all())

    def test_solve_parcel_lagrangian_excludes_unlearned_q_low(self):
        e = np.array([10.0])
        alphas = np.array([0.50, 0.75, 0.85, 0.90, 0.95, 0.975])
        # q50=150, q75=200 => q_low = 150 - 1.2*50 = 90, q_low - 24 = 66
        # With tiny lam/mu, unconstrained argmin would collapse to q_low - 24 = 66.
        # Excluding q_low & q_low - 24 should pick q50 - 24 = 126 (NOT 66, and NOT forced >= 150).
        cdf_total = np.array([[150.0, 200.0, 230.0, 250.0, 280.0, 310.0]])
        t_star = solve_parcel_lagrangian(alphas, cdf_total, e, lam_norm=1.0, mu_norm=1.0)
        self.assertAlmostEqual(float(t_star[0]), 126.0, places=5)

    def test_agg_sql_excludes_aug31_and_snapshot_asof(self):
        for trk in ("F", "S"):
            self.assertIn("2026-08-31", _agg_sql("route_key", trk, "2026-09-01 00:00:00"))
            self.assertIn("2026-08-31", _agg_city_sql("lsp_state_city_key", trk, "2026-09-01 00:00:00"))
        self.assertEqual(_resolve_snapshot_asof("2026-08-25 00:00:00"), "2026-08-24 00:00:00")
        self.assertEqual(_resolve_snapshot_asof("2026-09-04 00:00:00"), "2026-09-04 00:00:00")

    def test_v2_encoder_optional_feature_switches(self):
        e2 = V2Encoder("E2")
        e2_ptl = V2Encoder("E2", use_port_to_lm=True)
        e2_city = V2Encoder("E2", use_city_stats=True)
        e3_lite = V2Encoder("E3_LITE")
        self.assertEqual(len(e2_ptl.feature_cols) - len(e2.feature_cols), len(PORT_TO_LM_NUM_COLS))
        self.assertEqual(len(e2_city.feature_cols) - len(e2.feature_cols), len(CITY_NUM_COLS))
        self.assertEqual(len(e3_lite.feature_cols) - len(e2.feature_cols), len(E3_LITE_NUM_COLS))

    def test_sliding_5d_drift_vol_and_null_stddev_fallback(self):
        with TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "syn.duckdb"
            con = duckdb.connect(str(db_path))
            try:
                rows = []
                # LSP_A: 15 consecutive days, 30 rows/day -> 5-day windows have 150 rows & 5 distinct days
                # Step jump +20h on day 6..10 and -10h on day 11..15 produces non-zero 5-day lag diffs
                for day_idx in range(15):
                    d_str = f"2026-08-{day_idx + 1:02d} 12:00:00"
                    base_val = 100.0 if day_idx < 5 else (125.0 if day_idx < 10 else 110.0)
                    for _ in range(30):
                        rows.append(("LSP_A", "CH_1", d_str, base_val))
                # LSP_B: 8 days (1..8) -> valid windows at d_end=4..9; only 1 five-day lag diff (day 9 - day 4) => STDDEV is NULL -> prior_vol
                for day_idx in range(8):
                    d_str = f"2026-08-{day_idx + 1:02d} 12:00:00"
                    for _ in range(30):
                        rows.append(("LSP_B", "CH_1", d_str, 100.0 + day_idx * 2.0))
                df_syn = pd.DataFrame(rows, columns=["lgs_company_nm", "shpp_chnl", "pay_time", "remaining_hours"])
                df_syn["pay_time"] = pd.to_datetime(df_syn["pay_time"])
                con.execute("CREATE TABLE train AS SELECT * FROM df_syn")
            finally:
                con.close()

            vol = estimate_causal_res_drift_vol("F", "2026-08-20 00:00:00", db_path, prior_vol=15.0)
            self.assertIn("LSP_A", vol)
            self.assertTrue(6.0 <= vol["LSP_A"] <= 35.0)
            # Single-diff provider must cleanly fall back to prior_vol without NaN
            self.assertEqual(vol["LSP_B"], 15.0)

    def test_agg_sql_runtime_excludes_aug31(self):
        con = duckdb.connect()
        try:
            cols = [
                "wh_h", "sub_wh_h", "pre_flt_h", "flt_delay_h", "flt_h",
                "cust_w_h", "port_to_lm_h", "lm_tr_h", "lm_h", "wfc_flag", "wfc_wait_h",
            ]
            clocks = ["wh_out_ts", "sub_wh_ts", "pre_flt_ts", "flt_ts", "cust_ts", "port_to_lm_ts", "lm_tr_ts"]
            val_sql = ", ".join("1.0 AS " + c for c in cols)
            clk_sql = ", ".join("TIMESTAMP '2026-08-15 01:00:00' AS " + c for c in clocks)
            con.execute(
                f"CREATE TABLE stage_base AS "
                f"SELECT 'g' AS grp, TIMESTAMP '2026-08-30 12:00:00' AS pay_time, "
                f"TIMESTAMP '2026-08-10 00:00:00' AS issue_time, TIMESTAMP '2026-08-20 00:00:00' AS sign_time, "
                f"100.0 AS remaining_hours, {clk_sql}, {val_sql} "
                f"UNION ALL "
                f"SELECT 'g' AS grp, TIMESTAMP '2026-08-31 12:00:00' AS pay_time, "
                f"TIMESTAMP '2026-08-10 00:00:00' AS issue_time, TIMESTAMP '2026-08-20 00:00:00' AS sign_time, "
                f"999.0 AS remaining_hours, {clk_sql}, {val_sql}"
            )
            for trk in ("F", "S"):
                res = con.execute(_agg_sql("grp", trk, "2026-09-01 00:00:00")).fetchdf().iloc[0]
                self.assertEqual(int(res["cnt_base"]), 1)
                self.assertAlmostEqual(float(res["rem_p50"]), 100.0, places=4)
                res_c = con.execute(_agg_city_sql("grp", trk, "2026-09-01 00:00:00")).fetchdf().iloc[0]
                self.assertEqual(int(res_c["cnt_wfc"]), 1)
        finally:
            con.close()


class V4ModelTests(unittest.TestCase):
    def test_independent_lin_log_fixed_rounds(self):
        rng = np.random.default_rng(123)
        n = 300
        X = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.uniform(size=n)})
        y = np.maximum(1.0, 100.0 + 20.0 * X["x1"].to_numpy() + rng.normal(0, 5, size=n)).astype(np.float32)
        bundle, it_avg = fit_quantile_bundle(
            X, y, cat_cols=[], alphas=(0.50, 0.90),
            fixed_rounds={"lin": {0.50: 7, 0.90: 9}, "log": {0.50: 11, 0.90: 15}},
            target_transform="blend",
            params_override={"min_child_samples": 10, "num_threads": 2},
        )
        self.assertEqual(bundle["__iters__"]["lin"], {0.50: 7, 0.90: 9})
        self.assertEqual(bundle["__iters__"]["log"], {0.50: 11, 0.90: 15})
        self.assertEqual(it_avg, {0.50: 9, 0.90: 12})

    def test_hetero_log_params_override(self):
        rng = np.random.default_rng(123)
        n = 300
        X = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.uniform(size=n)})
        y = np.maximum(1.0, 100.0 + 20.0 * X["x1"].to_numpy() + rng.normal(0, 5, size=n)).astype(np.float32)
        bundle, _ = fit_quantile_bundle(
            X, y, cat_cols=[], alphas=(0.50, 0.90),
            fixed_rounds={"lin": {0.50: 5, 0.90: 5}, "log": {0.50: 5, 0.90: 5}},
            target_transform="blend",
            params_override={"min_child_samples": 10, "num_threads": 2},
            log_params_override={"num_leaves": 15, "extra_trees": True, "seed": 2027},
        )
        self.assertEqual(bundle["__mode__"], "blend")
        self.assertIn(0.90, bundle["lin"])
        self.assertIn(0.90, bundle["log"])


if __name__ == "__main__":
    unittest.main()
