import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
from f4.acceptance6 import validate_registration, verify_hashes, claim_run, pair_predictions, verdict, run_acceptance, fit_b0, seal
from f4.research5 import OffsetRule
from f4.scoring import guard_fold

REG=json.loads(Path('config/research6.json').read_text())
CFG=json.loads(Path('config/research5.json').read_text())
class Acceptance6Tests(unittest.TestCase):
 def test_only_registered_two_strategies(self):
  validate_registration(REG)
  for changes in [{'strategies':['C_old']},{'strategies':['C_old','C_old_tail','raw']},{'fold':'F1'},{'expected_outer_n':1}]:
   with self.assertRaises(ValueError):validate_registration(dict(REG,**changes))
 def test_missing_or_drifted_fingerprints(self):
  from f4.data import sha256_file
  with tempfile.TemporaryDirectory() as temp:
   root=Path(temp);p=root/'a';p.write_text('old');hs={'a':sha256_file(p)}
   verify_hashes(root,hs);p.write_text('new')
   with self.assertRaises(ValueError):verify_hashes(root,hs)
 def test_unregistered_F3_rejected_before_cache(self):
  with tempfile.TemporaryDirectory() as temp,patch('f4.acceptance6.open_cache',side_effect=AssertionError('data access')):
   with self.assertRaises((PermissionError,FileNotFoundError)):run_acceptance('bad',root=Path(temp))
 def test_claim_is_once_and_revealed_failure_not_retryable(self):
  with tempfile.TemporaryDirectory() as temp:
   p=Path(temp)/'state.json';claim_run(p,'one','hash')
   with self.assertRaises(PermissionError):claim_run(p,'two','hash')
   p.write_text(json.dumps({'status':'failed','exposed':False,'lock_hash':'hash'}));claim_run(p,'two','hash')
   p.write_text(json.dumps({'status':'failed','exposed':True,'lock_hash':'hash'}))
   with self.assertRaises(PermissionError):claim_run(p,'three','hash')
 def test_pair_only_tail_provider_and_floor(self):
  d=pd.DataFrame({'lgs_company_nm':['LSP_0004','other'],'elapsed_hours':[200.,0.]})
  ref,cand=pair_predictions(d,np.array([100.,20.]),OffsetRule({},0.),{'provider':'LSP_0004','amount':48.})
  np.testing.assert_array_equal(ref,cand)
  d.elapsed_hours=[0.,0.];ref,cand=pair_predictions(d,np.array([100.,20.]),OffsetRule({},0.),{'provider':'LSP_0004','amount':48.})
  np.testing.assert_array_equal(cand-ref,[48.,0.])
 def test_verdict_three_cases_and_separate_tail_gate(self):
  ref={'A':100.,'groups':{'LSP_0004':{'ontime_rate':.95,'severe_rate':.05}}}
  for score,rate,label in [(90.,.04,'overall_better'),(105.,.05,'acceptable_not_better'),(111.,.05,'failed')]:
   cand={'A':score,'groups':{'LSP_0004':{'ontime_rate':.95,'severe_rate':rate}}}
   result=verdict(ref,cand,CFG['gates'],.03);self.assertEqual(result['classification'],label);self.assertFalse(result['tail_target_passed'])
 def test_ordinary_guard_preserved(self):
  from f4.splits import load_config
  with self.assertRaises(PermissionError):guard_fold('F3',load_config())
 def test_model_cutoff_support_and_roundtrip(self):
  import duckdb
  con=duckdb.connect(':memory:')
  con.execute("CREATE TABLE train AS SELECT * FROM (VALUES ('a','g',10.,TIMESTAMP '2026-08-01',TIMESTAMP '2026-08-02'),('b','g',1000.,TIMESTAMP '2026-08-01',TIMESTAMP '2026-08-03')) t(pkg_no,lgs_company_nm,y_total_hours,issue_time,sign_time)")
  with tempfile.TemporaryDirectory() as temp:
   cfg=dict(CFG,min_fit_count=2,model_min_provider_count=1)
   model,meta=fit_b0(con,'2026-08-03',cfg,[],Path(temp),{'models':{}});self.assertIsNone(model)
   cfg['min_fit_count']=1;model,meta=fit_b0(con,'2026-08-03',cfg,[],Path(temp),{'models':{}})
   self.assertEqual(model.groups['g'],10.);self.assertEqual(meta['membership']['count'],1)
  con.close()

class AcceptanceAuthorizationTests(unittest.TestCase):
 def test_authorization_rejects_config_drift_and_extra_strategy(self):
  from f4.acceptance6 import authorize
  from f4.data import sha256_file
  with tempfile.TemporaryDirectory() as temp:
   root=Path(temp);report=root/'reports/research6';report.mkdir(parents=True)
   config=root/'config.json';config.write_text('frozen')
   lock={'status':'sealed','strategies':['C_old','C_old_tail'],'fingerprints':{'config.json':sha256_file(config)},'evidence':{}}
   path=report/'acceptance_lock.json';path.write_text(json.dumps(lock))
   with patch('f4.acceptance6.original',return_value=(REG,{})),patch('f4.acceptance6.locked_paths',return_value=[config]):
    authorize(root);config.write_text('drifted')
    with self.assertRaises(ValueError):authorize(root)
    config.write_text('frozen');lock['strategies'].append('extra');path.write_text(json.dumps(lock))
    with self.assertRaises(PermissionError):authorize(root)
 def test_seal_requires_test_and_development_evidence(self):
  with tempfile.TemporaryDirectory() as temp:
   root=Path(temp);(root/'reports/research6').mkdir(parents=True)
   with patch('f4.acceptance6.original',return_value=(REG,{})):
    with self.assertRaises(FileNotFoundError):seal(root)

class ClaimConcurrencyTests(unittest.TestCase):
 def test_failed_retry_transition_uses_exclusive_os_lock(self):
  import fcntl
  with tempfile.TemporaryDirectory() as temp:
   p=Path(temp)/'state.json';p.write_text(json.dumps({'status':'failed','exposed':False,'lock_hash':'hash'}))
   real=fcntl.flock
   with patch('fcntl.flock',wraps=real) as lock:
    claim_run(p,'retry','hash')
    self.assertTrue(any(call.args[1]==fcntl.LOCK_EX for call in lock.call_args_list))
 def test_concurrent_failed_retries_have_one_winner(self):
  from concurrent.futures import ThreadPoolExecutor
  import threading
  with tempfile.TemporaryDirectory() as temp:
   p=Path(temp)/'state.json';p.write_text(json.dumps({'status':'failed','exposed':False,'lock_hash':'hash'}));barrier=threading.Barrier(8)
   def attempt(i):
    barrier.wait()
    try:claim_run(p,'retry'+str(i),'hash');return True
    except PermissionError:return False
   with ThreadPoolExecutor(max_workers=8) as pool:answers=list(pool.map(attempt,range(8)))
   self.assertEqual(sum(answers),1)

class FallbackReportingTests(unittest.TestCase):
 def test_reported_offset_includes_unknown_provider_fallback(self):
  from f4.acceptance6 import reported_offsets
  rule=OffsetRule({'known':2.},7.)
  self.assertEqual(reported_offsets(['known','unknown'],rule),{'known':2.,'unknown':7.})
