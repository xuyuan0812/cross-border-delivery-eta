"""Synthetic-only diagnostics tests: cutoff leakage, joins and penalty attribution."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import duckdb
import pandas as pd

from f4.data import dump, sha256_file
from f4.splits import load_config


def ids_hash(ids):
    return hashlib.sha256(''.join(x + '\n' for x in sorted(ids)).encode()).hexdigest()


class Diagnostics4Tests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.base = self.root / 'baseline'
        self.base.mkdir()
        self.out = self.root / 'diagnostics'
        self.con = duckdb.connect()
        data = pd.DataFrame({
            'pkg_no': ['q0', 'q1', 'q2', 'q3', 'v0', 'v1', 'v2', 'v3'],
            'issue_time': pd.to_datetime([
                '2026-08-16', '2026-08-16 12:00', '2026-08-17', '2026-08-24 23:00',
                '2026-09-01', '2026-09-01', '2026-09-02', '2026-09-02'], format='mixed'),
            'sign_time': pd.to_datetime([
                '2026-08-31', '2026-09-01', '2026-09-02', '2026-08-31',
                '2026-09-03', '2026-09-04', '2026-09-06', '2026-09-20']),
            'y_total_hours': [90., 124., 125., 100., 100., 124., 125., 200.],
            'elapsed_hours': [1.] * 8,
            'lgs_company_nm': ['LSP_0004'] * 8,
            'shpp_chnl': ['A', 'A', 'B', None, 'A', 'A', 'A', 'B'],
            'mode_category': ['M'] * 8,
            'shpp_prvn_nm': ['S1', 'S2'] * 4,
        })
        self.con.register('synthetic', data)
        self.con.execute('CREATE TABLE train AS SELECT * FROM synthetic')
        self.manifest = {
            'run_id': 'synthetic', 'fold': 'F1', 'status': 'success', 'smoke': False,
            'times': load_config()['folds']['F1'], 'prediction_sha256': {}, 'artifacts': {},
            'memberships': {
                'calibration_candidates': {'count': 4, 'id_sha256': ids_hash(['q0', 'q1', 'q2', 'q3'])},
                'outer': {'count': 4, 'id_sha256': ids_hash(['v0', 'v1', 'v2', 'v3'])},
            },
        }
        for kind in ['B0', 'B2']:
            for split in ['Q', 'V']:
                for strategy in ['raw', '14']:
                    name = f'{kind}_{split}_{strategy}.csv.gz'
                    # Reversed file order proves predictions are joined by ID.
                    pd.DataFrame({'pkg_no': [f'{split.lower()}{i}' for i in reversed(range(4))],
                                  'pred_hours': [100. if strategy == 'raw' else 110.] * 4}).to_csv(
                                      self.base / name, index=False, compression='gzip')
                    digest = sha256_file(self.base / name)
                    self.manifest['prediction_sha256'][name] = digest
                    self.manifest['artifacts'][name] = digest
        self.save_manifest()

    def tearDown(self):
        self.con.close()
        self.tmp.cleanup()

    def save_manifest(self):
        dump(self.base / 'manifest.json', self.manifest)

    def generate(self):
        from f4.diagnostics4 import generate_diagnostics
        return generate_diagnostics(self.con, 'F1', self.base, self.out)

    def rows(self, path):
        return json.loads((self.out / path).read_text())

    def test_cutoff_is_strict_and_future_truth_is_separate(self):
        result = self.generate()
        known = next(r for r in self.rows('q_known.json') if
                     r['model'] == 'B0' and r['strategy'] == 'raw' and r['dimension'] == 'provider')
        self.assertEqual((known['n_candidates'], known['n_known'], known['n_evaluated']), (4, 2, 2))
        self.assertEqual(known['known_fraction'], .5)
        self.assertEqual((known['residual_mean'], known['residual_q90'], known['residual_q97']), (-5., 0., 0.))
        self.assertEqual((known['ontime_rate'], known['severe_rate']), (1., 0.))
        future = next(r for r in self.rows('diagnostic_future/q_all.json') if
                      r['model'] == 'B0' and r['strategy'] == 'raw' and r['dimension'] == 'provider')
        self.assertEqual((future['n_evaluated'], future['residual_mean']), (4, 9.75))
        self.assertEqual((future['ontime_rate'], future['severe_rate']), (.5, .25))
        self.assertEqual(future['label_scope'], 'diagnostic_future')
        self.assertFalse(future['calibration_allowed'])
        ages = [r for r in self.rows('q_known.json') if
                r['model'] == 'B0' and r['strategy'] == 'raw' and r['dimension'] == 'age_days']
        self.assertEqual({r['group']: r['n_candidates'] for r in ages}, {'7': 1, '15': 2, '16': 1})
        age15 = next(r for r in ages if r['group'] == '15')
        self.assertEqual(age15['n_known'], 0)
        self.assertIsNone(age15['residual_q90'])
        self.assertEqual(result['status'], 'success')
        self.assertTrue((self.out / 'q_known.csv').exists())

    def test_subgroup_severe_penalty_uses_whole_provider_denominator(self):
        self.generate()
        rows = [r for r in self.rows('provider_0004.json') if
                r['model'] == 'B0' and r['strategy'] == 'raw' and r['split'] == 'V'
                and r['dimension'] == 'channel']
        self.assertEqual(len(rows), 2)
        self.assertEqual({r['group']: r['candidate_share'] for r in rows}, {'A': .75, 'B': .25})
        self.assertEqual({r['group']: r['severe_n'] for r in rows}, {'A': 1, 'B': 1})
        self.assertAlmostEqual(sum(r['severe_penalty_allocation'] for r in rows), 235.)
        self.assertAlmostEqual(sum(r['severe_rate_penalty_component'] for r in rows), 250.)
        self.assertTrue(all(r['provider_n_evaluated'] == 4 for r in rows))
        self.assertTrue(all(r['provider_severe_penalty'] == 235. for r in rows))
        self.assertTrue(all(r['severe_penalty_allocation'] == 117.5 for r in rows))
        q = [r for r in self.rows('provider_0004.json') if
             r['model'] == 'B0' and r['strategy'] == 'raw' and r['split'] == 'Q'
             and r['dimension'] == 'channel' and r['label_scope'] == 'known_at_C']
        self.assertEqual(sum(r['n_candidates'] for r in q), 4)  # NULL channel retained.
        a = next(r for r in rows if r['group'] == 'A')
        self.assertEqual((a['q_candidate_share'], a['v_candidate_share'], a['share_change_v_minus_q']), (.5, .75, .25))

    def test_changed_prediction_hash_is_rejected(self):
        path = self.base / 'B2_V_14.csv.gz'
        path.write_bytes(path.read_bytes() + b'tamper')
        with self.assertRaisesRegex(ValueError, 'SHA256'):
            self.generate()
        self.assertFalse((self.out / 'q_known.json').exists())

    def test_prediction_id_mismatch_is_rejected_even_with_updated_hash(self):
        name = 'B0_Q_raw.csv.gz'
        pd.DataFrame({'pkg_no': ['q0', 'q1', 'q2', 'wrong'], 'pred_hours': [100.] * 4}).to_csv(
            self.base / name, index=False, compression='gzip')
        self.manifest['prediction_sha256'][name] = sha256_file(self.base / name)
        self.manifest['artifacts'][name] = sha256_file(self.base / name)
        self.save_manifest()
        with self.assertRaisesRegex(ValueError, 'ID'):
            self.generate()

    def test_membership_fingerprint_is_required(self):
        self.manifest['memberships']['outer']['id_sha256'] = 'bad'
        self.save_manifest()
        with self.assertRaisesRegex(ValueError, 'membership'):
            self.generate()

    def test_f3_is_rejected_before_connection_or_output_access(self):
        from f4.diagnostics4 import generate_diagnostics
        with self.assertRaises(PermissionError):
            generate_diagnostics(None, 'F3', '/does/not/exist', self.out)
        self.assertFalse(self.out.exists())


if __name__ == '__main__':
    unittest.main()
