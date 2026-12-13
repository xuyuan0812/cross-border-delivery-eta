"""Synthetic contracts for cutoff-safe reusable fourth-stage model fits."""
import hashlib
import importlib
import json
import tempfile
import unittest
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from f4.features import FeatureEncoder
from f4.schema import STATIC


def inputs(ids, start='2026-08-01'):
    n = len(ids)
    frame = pd.DataFrame({c: ['01'] * n for c in STATIC})
    frame['pkg_no'] = ids
    frame['pkg_goods_cnt'] = np.arange(n) % 5 + 1
    frame['weight'] = np.arange(n, dtype=float)
    frame['elapsed_hours'] = 2.0
    frame['pay_time'] = pd.date_range(start, periods=n, freq='h')
    frame['issue_time'] = frame.pay_time + pd.Timedelta(hours=2)
    return frame


class Models4Tests(unittest.TestCase):
    def setUp(self):
        # A missing entry point is reported as the intended RED assertion.
        try:
            self.module = importlib.import_module('f4.models4')
        except ModuleNotFoundError:
            self.fail('Reusable cutoff-safe fit_predict is not implemented')
        self.assertTrue(callable(getattr(self.module, 'fit_predict', None)))
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.out = Path(self.tmp.name)
        self.cfg = json.loads(Path('config/baselines.json').read_text())
        self.cfg.update(num_threads=1, max_rounds=5, early_stopping_rounds=1)
        self.selection = dict(params=dict(num_leaves=7, min_data_in_leaf=5), rounds=[2, 3])

    def database(self, n=120):
        frame = inputs([f'fit{i:04}' for i in range(n)])
        frame['y_total_hours'] = 20.0 + np.arange(n) % 40
        frame['sign_time'] = frame.pay_time + pd.to_timedelta(frame.y_total_hours, unit='h')
        con = duckdb.connect(':memory:')
        self.addCleanup(con.close)
        # Opposite physical order catches accidental positional label use.
        source = frame.iloc[::-1].copy()
        con.register('source', source)
        con.execute('CREATE TABLE train AS SELECT * FROM source')
        return con, frame

    def fit(self, con, targets=None, **kwargs):
        args = dict(con=con, fit_where="pkg_no LIKE 'fit%'", targets=targets or {'V': inputs(['000002', '000001'], '2026-09-01')},
                    kind='B0', selection={}, cfg=self.cfg, out=self.out,
                    tag='R1', cutoff='2026-09-01')
        args.update(kwargs)
        return self.module.fit_predict(**args)

    def test_b0_roundtrip_and_membership_ignore_future_truth(self):
        con, frame = self.database()
        target = inputs(['000002', '000001'], '2026-09-01')
        # The target labels exist in the source, but must never enter a fit.
        future = target.assign(sign_time=pd.Timestamp('2026-12-01'), y_total_hours=10000.)
        con.register('future', future)
        con.execute('INSERT INTO train BY NAME SELECT * FROM future')
        pred, meta = self.fit(con, {'V': target})
        np.testing.assert_array_equal(pred['V'], [55., 55.])
        expected_hash = hashlib.sha256(''.join(x + '\n' for x in sorted(frame.pkg_no)).encode()).hexdigest()
        self.assertEqual(meta['fit_membership']['id_sha256'], expected_hash)
        self.assertEqual(meta['fit_membership']['n'], 120)
        self.assertEqual(meta['fit_membership']['by_provider'], {'01': 120})
        self.assertEqual(pd.Timestamp(meta['max_sign_time']), frame.sign_time.max())
        self.assertTrue(meta['model_reload_exact'])
        self.assertTrue(meta['prediction_reload_exact'])
        self.assertIn('official train', meta['source_pool']['semantics'])
        self.assertGreaterEqual(meta['fit_seconds'], 0.)
        saved = pd.read_csv(self.out / 'R1_V_raw.csv.gz', dtype={'pkg_no': str}, float_precision='round_trip')
        self.assertEqual(saved.pkg_no.tolist(), ['000002', '000001'])
        np.testing.assert_array_equal(saved.pred_hours, pred['V'])
        self.assertEqual(json.loads((self.out / 'R1_metadata.json').read_text())['fit_membership']['n'], 120)

    def test_fit_issue_and_sign_cutoffs_are_strict(self):
        for column in ['issue_time', 'sign_time']:
            with self.subTest(column=column):
                con, _ = self.database()
                con.execute(f"UPDATE train SET {column}=TIMESTAMP '2026-09-01' WHERE pkg_no='fit0000'")
                with self.assertRaisesRegex(ValueError, 'cutoff'):
                    self.fit(con)

    def test_fit_ids_cannot_overlap_any_prediction_target(self):
        con, frame = self.database()
        with self.assertRaisesRegex(ValueError, 'overlap'):
            self.fit(con, {'V': inputs(['new']), 'W': frame[STATIC + ['elapsed_hours']].iloc[:1]})
        self.assertEqual(list(self.out.iterdir()), [])

    def test_b0_also_rejects_target_truth_and_node_columns(self):
        con, _ = self.database()
        for column in ['sign_time', 'y_total_hours', 'remaining_hours', 'pack_time']:
            with self.subTest(column=column), self.assertRaisesRegex(ValueError, 'Forbidden'):
                self.fit(con, {'V': inputs(['new']).assign(**{column: 0.})})

    def test_future_signs_are_only_allowed_for_explicit_r3(self):
        con, _ = self.database()
        con.execute("UPDATE train SET sign_time=TIMESTAMP '2026-10-01' WHERE pkg_no='fit0000'")
        with self.assertRaisesRegex(ValueError, 'R3'):
            self.fit(con, offline=True)
        _, meta = self.fit(con, tag='B0_R3_C', offline=True)
        self.assertTrue(meta['offline'])
        self.assertEqual(meta['future_sign_count'], 1)
        self.assertIn('offline', meta['source_pool']['semantics'])
        con.execute("UPDATE train SET issue_time=TIMESTAMP '2026-09-01' WHERE pkg_no='fit0000'")
        with self.assertRaisesRegex(ValueError, 'cutoff'):
            self.fit(con, tag='B0_R3_C_bad', offline=True)

    def test_duplicates_and_empty_fit_fail_closed(self):
        con, _ = self.database()
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            self.fit(con, {'V': inputs(['new', 'new'])})
        with self.assertRaisesRegex(ValueError, 'Empty'):
            self.fit(con, fit_where='FALSE')
        con.execute("INSERT INTO train SELECT * FROM train WHERE pkg_no='fit0000'")
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            self.fit(con)

    def test_encoder_learns_only_fit_vocab_and_b2_rounds_persist(self):
        con, _ = self.database(240)
        target = inputs(['new0002', 'new0001'], '2026-09-01')
        target['shpp_chnl'] = 'ONLY_FUTURE'
        pred, meta = self.fit(con, {'V': target}, kind='B2', selection=self.selection, tag='B2_R1')
        enc = FeatureEncoder.load(self.out / 'B2_R1_encoder.json')
        self.assertNotIn('ONLY_FUTURE', enc.vocab['shpp_chnl'])
        self.assertTrue((enc.transform(target).shpp_chnl == -1).all())
        self.assertEqual(meta['rounds'], [2, 3])
        self.assertTrue(np.isfinite(pred['V']).all())
        self.assertTrue((pred['V'] >= target.elapsed_hours.to_numpy() + 1e-6).all())
        self.assertTrue(meta['model_reload_exact'])

    def test_b2_label_order_does_not_change_fit_or_early_stopping(self):
        con, _ = self.database(240)
        target = inputs([f'valid{i:03}' for i in range(80)], '2026-08-15')
        labels = pd.DataFrame(dict(pkg_no=target.pkg_no, sign_time=pd.Timestamp('2026-09-02'),
                                   y_total_hours=20. + np.arange(len(target)) % 40))
        # The caller checks validation label availability at its later selection cutoff.
        first, a = self.fit(con, {'U': target}, kind='B2', selection=self.selection,
                            tag='B2_inner1', valid=(target, labels))
        con.execute('CREATE OR REPLACE TABLE train AS SELECT * FROM train ORDER BY pkg_no')
        second, b = self.fit(con, {'U': target}, kind='B2', selection=self.selection,
                             tag='B2_inner2', valid=(target, labels.iloc[::-1]))
        np.testing.assert_array_equal(first['U'], second['U'])
        self.assertEqual(a['rounds'], b['rounds'])
        self.assertTrue(all(actual <= requested for actual, requested in zip(a['rounds'], [2, 3])))
        with self.assertRaisesRegex(ValueError, 'ID'):
            self.fit(con, {'U': target}, kind='B2', selection=self.selection,
                     tag='B2_innerbad', valid=(target, labels.iloc[:-1]))

    def test_reserved_f3_and_unsafe_artifact_names_fail_before_query(self):
        for tag in ['F3_R1', '../R1']:
            with self.subTest(tag=tag), self.assertRaises((PermissionError, ValueError)):
                self.fit(None, tag=tag)
        with self.assertRaises(ValueError):
            self.fit(None, {'../V': inputs(['new'])})


if __name__ == '__main__':
    unittest.main()
