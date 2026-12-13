import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import numpy as np
import pandas as pd

from f4.v2.features import _agg_sql
from scripts.run_v3_replacement import checked_prediction, compare, known_targets, historical_blocks


class TimeBoundaryTests(unittest.TestCase):
    def test_calibration_blocks_are_forward_only(self):
        blocks = historical_blocks(pd.Timestamp("2026-09-01"), [20, 16, 12])
        self.assertEqual(blocks, [
            (pd.Timestamp("2026-08-12"), pd.Timestamp("2026-08-16")),
            (pd.Timestamp("2026-08-16"), pd.Timestamp("2026-08-20")),
        ])

    def test_unknown_sign_is_censored_and_labels_join_by_id(self):
        inputs = pd.DataFrame({"pkg_no": ["b", "a"], "pay_time": pd.to_datetime(["2026-08-01"] * 2)})
        labels = pd.DataFrame({"pkg_no": ["a"], "y_total_hours": [140.0], "sign_time": pd.to_datetime(["2026-08-07"])})
        observed, event = known_targets(inputs, labels, pd.Timestamp("2026-08-10"))
        np.testing.assert_array_equal(observed, [216., 140.])
        np.testing.assert_array_equal(event, [0, 1])
        labels.loc[0, "sign_time"] = pd.Timestamp("2026-08-10")
        with self.assertRaises(ValueError):
            known_targets(inputs, labels, pd.Timestamp("2026-08-10"))

    def test_stage_and_plan_endpoints_must_both_be_available(self):
        con = duckdb.connect()
        try:
            columns = ["wh_h", "sub_wh_h", "pre_flt_h", "flt_delay_h", "flt_h", "cust_w_h", "lm_tr_h", "lm_h", "wfc_flag", "wfc_wait_h"]
            clock = ["wh_out_ts", "sub_wh_ts", "pre_flt_ts", "flt_ts", "cust_ts", "lm_tr_ts"]
            con.execute("CREATE TABLE stage_base AS SELECT 'g' AS grp, "
                        "TIMESTAMP '2026-08-01' AS pay_time, TIMESTAMP '2026-08-19' AS issue_time, "
                        "TIMESTAMP '2026-08-30' AS sign_time, TIMESTAMP '2026-08-21' AS arrive_time, "
                        "TIMESTAMP '2026-08-20' AS plantakeoff_time, NULL::TIMESTAMP AS wait_for_collect_time, "
                        "250.0 AS remaining_hours, "
                        + ", ".join("TIMESTAMP '2026-08-19 01:00' AS " + name for name in clock)
                        + ", " + ", ".join("1.0 AS " + name for name in columns))
            result = con.execute(_agg_sql("grp", "S", "2026-08-20", strict=True)).fetchdf().iloc[0]
            self.assertEqual(result.cnt_wh, 1)
            self.assertEqual(result.cnt_cust_rec7, 0)
            self.assertEqual(result.cnt_fd_rec7, 0)
            self.assertEqual(result.cnt_base, 0)
            con.execute("UPDATE stage_base SET issue_time=TIMESTAMP '2026-08-20'")
            self.assertEqual(con.execute(_agg_sql("grp", "S", "2026-08-20", strict=True)).fetchall(), [])
        finally:
            con.close()

    def test_written_predictions_align_by_id_and_respect_floor(self):
        inputs = pd.DataFrame({"pkg_no": ["001", "002"], "elapsed_hours": [5., 10.]})
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "pred.csv"
            path.write_text("pkg_no,pred_hours\n002,11\n001,6\n")
            np.testing.assert_array_equal(checked_prediction(path, inputs), [6., 11.])
            path.write_text("pkg_no,pred_hours\n002,10\n001,6\n")
            with self.assertRaises(ValueError):
                checked_prediction(path, inputs)
            path.write_text("pkg_no,pred_hours\n001,6\n001,7\n")
            with self.assertRaises(ValueError):
                checked_prediction(path, inputs)


class SelectionTests(unittest.TestCase):
    def test_tradeoff_tie_and_provider_gate(self):
        def metrics(a, severe=.03):
            return {"A": a, "groups": {f"LSP_{i:04}": {"ontime_rate": .95, "severe_rate": severe} for i in range(1, 9)}}
        rows = {name: {"C_old_tail": metrics(100), "EXACT": metrics(90), "LAGRANG_V3": metrics(90)} for name in ("F1", "F2")}
        gates = {"max_fold_a_increase": 10, "max_provider_severe_increase": .01,
                 "max_provider_ontime_decrease": .01, "comparison_epsilon": 1e-8}
        self.assertEqual(compare(rows, gates)["selected"], "EXACT")
        rows["F2"]["EXACT"] = metrics(90, .041)
        rows["F2"]["LAGRANG_V3"] = metrics(100)
        self.assertEqual(compare(rows, gates)["selected"], "C_old_tail")
