import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
from f4.research5 import OffsetRule, tail_rule, validate_oos, schedule, validate_config, decide, run

CFG=json.loads(Path('config/research5.json').read_text())
class Research5Tests(unittest.TestCase):
 def frame(self):
  return pd.DataFrame({'pkg_no':['a','b','c'],'issue_time':pd.to_datetime(['2026-08-08','2026-08-09','2026-08-10']),'sign_time':pd.to_datetime(['2026-08-11']*3),'lgs_company_nm':['LSP_0004']*3})
 def test_future_cutoff_and_train_overlap(self):
  d=self.frame();validate_oos(d,['2026-08-08']*3,'2026-09-01',set())
  for mode in ['issue','sign','overlap']:
   x=d.copy();ids=set()
   if mode=='issue':x.loc[0,'issue_time']=pd.Timestamp('2026-08-07 23:59:59')
   if mode=='sign':x.loc[0,'sign_time']=pd.Timestamp('2026-09-01')
   if mode=='overlap':ids={'a'}
   with self.assertRaises(ValueError):validate_oos(x,['2026-08-08']*3,'2026-09-01',ids)
 def test_schedule_configuration_drives_boundaries(self):
  cfg=dict(CFG);s=schedule('2026-09-01',cfg)
  self.assertEqual(s['middle'],pd.Timestamp('2026-08-25'))
  self.assertEqual(s['end'],pd.Timestamp('2026-08-11'))
  cfg['middle_days_before_C']=6;cfg['refresh_days']=2
  t=schedule('2026-09-01',cfg);self.assertEqual(t['middle'],pd.Timestamp('2026-08-26'));self.assertEqual(len(t['blocks']),2)
 def test_tail_shrink_clip_support_and_config(self):
  cfg=dict(CFG['tail'],min_count=3,shrink=3,clip_hours=10)
  d=self.frame();a=tail_rule(d,np.array([100.,100.,100.]),np.zeros(3),cfg)
  self.assertEqual(a['amount'],10)
  self.assertEqual(tail_rule(d.iloc[:2],np.ones(2)*100,np.zeros(2),cfg)['amount'],0)
  cfg['clip_hours']=60;self.assertEqual(tail_rule(d,np.ones(3)*100,np.zeros(3),cfg)['amount'],38)
  d.issue_time=pd.Timestamp('2026-08-08');self.assertEqual(tail_rule(d,np.ones(3)*100,np.zeros(3),cfg)['amount'],0)
 def test_offsets_roundtrip_unknown_floor(self):
  a=OffsetRule({'x':-100},7,.1);g=['x','unknown'];b=[1,2];e=[3,0]
  with tempfile.TemporaryDirectory() as tmp:
   p=Path(tmp)/'cal.json';a.save(p);r=OffsetRule.load(p)
   np.testing.assert_array_equal(a.predict(g,b,e),r.predict(g,b,e));np.testing.assert_allclose(r.predict(g,b,e),[3.1,9])
 def test_config_budget_and_unknown_candidates(self):
  validate_config(CFG)
  x=dict(CFG,max_new_candidates=8)
  with self.assertRaises(ValueError):validate_config(x)
  x=dict(CFG,strategies=CFG['strategies']+['surprise'])
  with self.assertRaises(ValueError):validate_config(x)
 def test_acceptance_is_not_improvement(self):
  ref={'A':100,'groups':{'x':{'ontime_rate':.95,'severe_rate':.02}}}
  good={'A':90,'groups':{'x':{'ontime_rate':.95,'severe_rate':.02}}}
  bad={'A':80,'groups':{'x':{'ontime_rate':.93,'severe_rate':.02}}}
  r=decide({'F1':{'C_old':ref,'good':good,'same':ref,'bad':bad},'F2':{'C_old':ref,'good':good,'same':ref,'bad':bad}},CFG['gates'])
  self.assertEqual(r['selected'],'good');self.assertTrue(r['candidates']['same']['acceptable']);self.assertFalse(r['candidates']['same']['replace']);self.assertFalse(r['candidates']['bad']['acceptable'])
 def test_f3_rejected_before_io(self):
  with patch('f4.research5.open_cache',side_effect=AssertionError('IO')):
   with self.assertRaises(PermissionError):run('F3','forbidden')
if __name__=='__main__':unittest.main()

class ModelSource5Tests(unittest.TestCase):
 def test_fit_minimum_and_provider_threshold_are_effective(self):
  import duckdb
  from f4.research5 import model_for_cut, assert_targets
  con=duckdb.connect(':memory:')
  con.execute("CREATE TABLE train AS SELECT * FROM (VALUES ('a','g',100.,TIMESTAMP '2026-08-01',TIMESTAMP '2026-08-02'),('b','h',200.,TIMESTAMP '2026-08-01',TIMESTAMP '2026-08-03')) t(pkg_no,lgs_company_nm,y_total_hours,issue_time,sign_time)")
  cfg=dict(CFG,min_fit_count=3,model_min_provider_count=2)
  with tempfile.TemporaryDirectory() as temp:
   m,meta=model_for_cut(con,'2026-08-04',cfg,[],Path(temp),{'models':{}})
   self.assertIsNone(m);self.assertEqual(meta['status'],'insufficient_fit')
   cfg['min_fit_count']=2
   m,meta=model_for_cut(con,'2026-08-04',cfg,[],Path(temp),{'models':{}})
   self.assertEqual(m.groups,{})
   cfg['model_min_provider_count']=1
   m,meta=model_for_cut(con,'2026-08-04',cfg,[],Path(temp),{'models':{}})
   self.assertEqual(m.groups,{'g':100.,'h':200.})
   # A forged target issue date cannot hide an overlapping actual fit ID.
   with self.assertRaises(ValueError):assert_targets(con,pd.DataFrame({'pkg_no':['a'],'issue_time':[pd.Timestamp('2026-08-05')]}),'2026-08-04')
  con.close()

class DecisionSerialization5Tests(unittest.TestCase):
 def test_reference_replace_is_a_json_boolean_not_truthy_string(self):
  from f4.data import dump
  ref={'A':100,'groups':{'g':{'ontime_rate':.95,'severe_rate':.02}}}
  result=decide({'F1':{'C_old':ref},'F2':{'C_old':ref}},CFG['gates'])
  with tempfile.TemporaryDirectory() as temp:
   path=Path(temp)/'selection.json';dump(path,result)
   restored=json.loads(path.read_text())
   self.assertIs(restored['candidates']['C_old']['replace'],False)

class VerifierFallback5Tests(unittest.TestCase):
 def test_unsupported_history_block_needs_no_model_and_rejects_stray_ids(self):
  from scripts.verify_research5 import verify_history_stream
  rows=pd.DataFrame({'pkg_no':['a'],'issue_time':[pd.Timestamp('2026-08-08')],'lgs_company_nm':['g'],'elapsed_hours':[0.]})
  manifest={'history_blocks':[{'start':'2026-08-08','end':'2026-08-09','model':{'status':'insufficient_fit'}}],
            'H_supported':{'count':0,'id_sha256':__import__('f4.baselines',fromlist=['id_hash']).id_hash([])},
            'times':{'C':'2026-09-01'},'config':CFG,'models':{}}
  with tempfile.TemporaryDirectory() as temp:
   empty=pd.DataFrame({'pkg_no':pd.Series(dtype=str),'pred_hours':pd.Series(dtype=float)})
   verify_history_stream(Path(temp),manifest,rows,empty,'fresh')
   with self.assertRaises(AssertionError):verify_history_stream(Path(temp),manifest,rows,pd.DataFrame({'pkg_no':['a'],'pred_hours':[10.]}),'fresh')
