import unittest
import numpy as np
import pandas as pd
from f4.research4 import mature_mask, transfer_offsets, RiskAdjustment, check_oos, run

class ResearchTests(unittest.TestCase):
 def test_maturity_strict_and_unknown(self):
  d=pd.DataFrame({'issue_time':pd.to_datetime(['2026-08-17 23:59:59','2026-08-18 00:00:00','2026-08-17 00:00:00']), 'sign_time':pd.to_datetime(['2026-08-31','2026-08-31','2026-09-01'])})
  self.assertEqual(mature_mask(d,'2026-09-01',14).tolist(),[True,False,False])
 def test_transfer_uses_paired_oos_tail_and_global_fallback(self):
  cfg=dict(min_count=2,shrink=0,clip_hours=120)
  out=transfer_offsets(['a','a','b'],[100,200,150],[50,100,50],[70,120,70],{'a':40,'b':50},cfg)
  self.assertEqual(out['correction']['a'],-20);self.assertEqual(out['offsets']['a'],20)
  self.assertEqual(out['correction']['b'],out['global_correction'])
 def test_oos_cutoff_and_overlap(self):
  d=pd.DataFrame({'pkg_no':['a'],'issue_time':pd.to_datetime(['2026-08-25']),'sign_time':pd.to_datetime(['2026-09-01'])})
  with self.assertRaises(ValueError):check_oos(d,'2026-08-25','2026-09-01',set())
  with self.assertRaises(ValueError):check_oos(d,'2026-08-25','2026-09-02',{'a'})
  check_oos(d,'2026-08-25','2026-09-02',set())
 def test_risk_unknown_and_small_fallback(self):
  d=pd.DataFrame(dict(lgs_company_nm=['LSP_0004']*4+['other'],mode_category=['a','a','b','c','a']))
  cfg=dict(provider='LSP_0004',min_count=2,top_k=2,shrink=0,clip_hours=48)
  m=RiskAdjustment('mode_category',cfg).fit(d,np.array([200,200,100,100,500]))
  self.assertEqual(m.predict(d)[-1],0)
  self.assertEqual(m.predict(d.assign(mode_category='NEW')).sum(),0)
 def test_f3_first(self):
  with self.assertRaises(PermissionError):run('F3','forbidden')

class RoundPolicyTests(unittest.TestCase):
 def test_fixed_budget_not_replaced_by_early_training_exhaustion(self):
  from f4.research4 import refit_rounds
  self.assertEqual(refit_rounds('fixed100',[100,100],[1,1]),[100,100])
  self.assertEqual(refit_rounds('age6',[300,300],[1,7]),[1,7])

class RiskSerializationTests(unittest.TestCase):
 def test_seen_other_distinct_from_unknown_after_reload(self):
  from f4.research4 import RiskAdjustment
  d=pd.DataFrame(dict(lgs_company_nm=['LSP_0004']*8,mode_category=['a']*3+['b']*3+['c']*2))
  m=RiskAdjustment('mode_category',dict(provider='LSP_0004',top_k=2,min_count=2,shrink=0,clip_hours=48)).fit(d,np.array([200]*6+[100]*2))
  restored=RiskAdjustment.from_metadata(m.metadata())
  v=pd.DataFrame(dict(lgs_company_nm=['LSP_0004']*2,mode_category=['c','never_seen']))
  np.testing.assert_array_equal(m.predict(v),restored.predict(v))
  self.assertNotEqual(restored.predict(v)[0],0)
  self.assertEqual(restored.predict(v)[1],0)

class SupplementalRiskTests(unittest.TestCase):
 def test_three_state_groups_use_count_selection_and_other_support(self):
  d=pd.DataFrame(dict(lgs_company_nm=['LSP_0004']*10,shpp_prvn_nm=['z']*4+['a']*3+['b']*2+['c']))
  m=RiskAdjustment('shpp_prvn_nm',dict(provider='LSP_0004',top_k=3,min_count=2,shrink=1000,clip_hours=48)).fit(d,np.arange(10.))
  self.assertEqual(m.top,['z','a','b'])
  self.assertEqual(m.effects['__OTHER__'],0)
