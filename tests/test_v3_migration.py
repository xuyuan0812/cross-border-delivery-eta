import unittest

import numpy as np
import pandas as pd

from scripts.run_v3_migration import apply_route, fitted_rounds
from scripts.freeze_v3_submission import new_channel_mask


class TransferTests(unittest.TestCase):
    def test_route_override_is_local_non_decreasing_and_uses_fallback(self):
        frame = pd.DataFrame({
            "lgs_company_nm": ["small", "missing", "big", "small"],
            "physical_route": [True, True, False, True],
        })
        base = np.array([20., 20., 20., 20.])
        actual = apply_route(frame, base, {"small": 3., "big": 9.}, 5., {"small": 7., "big": 40.})
        np.testing.assert_array_equal(actual, [24., 20., 20., 24.])
        np.testing.assert_array_equal(apply_route(frame, base, {"small": 3.}, 5., {"small": 2.}), base)

    def test_fitting_rounds_preserve_preregistered_refit_rule(self):
        result = fitted_rounds([{"BT_0001": {".9": 400}}, {"BT_0001": {".9": 380}}])
        self.assertEqual(result, {"BT_0001": {.9: 429}})
        with self.assertRaises(ValueError):
            fitted_rounds([{"BT_0001": {".9": 400}}, {"BT_0002": {".9": 380}}])

    def test_submission_route_requires_all_three_frozen_conditions(self):
        rows = pd.DataFrame({
            "lgs_company_nm": ["LSP_0001", "LSP_0001", "LSP_0002", "LSP_0001", "LSP_0001"],
            "shpp_chnl": ["CH_0051", "CH_0228", "CH_0051", "CH_0053", "CH_0053"],
            "physical_route": [True, True, True, False, True],
        })
        np.testing.assert_array_equal(new_channel_mask(rows), [True, False, False, False, True])
