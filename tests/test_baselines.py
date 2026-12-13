import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from f4.schema import STATIC, NODES
from f4.features import FeatureEncoder
from f4.models import empirical_quantile, promise, FixedQuantiles, fit_booster, load_booster
from f4.calibration import JointCalibrator, ExactObjective, official_metrics
from f4.baselines import validate_supervision, run


def inputs(n=200):
    d=pd.DataFrame({c:['01']*n for c in STATIC})
    d['pkg_no']=[str(i) for i in range(n)]
    d['pkg_goods_cnt']=np.arange(n)%5+1
    d['weight']=np.arange(n)/10
    d['elapsed_hours']=np.arange(n)%12+1.
    d['pay_time']=pd.date_range('2026-08-01',periods=n,freq='h')
    d['issue_time']=d.pay_time+pd.Timedelta(hours=12)
    return d

class FeatureModelTests(unittest.TestCase):
    def test_allowlist_and_unknown_reuse(self):
        d=inputs(); enc=FeatureEncoder().fit(d); x=enc.transform(d)
        self.assertFalse(set(x)&set(NODES+['pkg_no','shpp_post_no','y_total_hours','remaining_hours']))
        for bad in ['y_total_hours','remaining_hours']+NODES:
            with self.subTest(bad=bad),self.assertRaises(ValueError):enc.transform(d.assign(**{bad:0}))
        v=d.copy();v['shpp_chnl']='NEW'; a=enc.transform(v)
        self.assertTrue((a.shpp_chnl==-1).all());self.assertTrue((x.shpp_chnl==0).all())
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'enc.json';enc.save(p)
            pd.testing.assert_frame_equal(a,FeatureEncoder.load(p).transform(v))
    def test_quantiles_floor_crossing_and_fallback(self):
        self.assertEqual(empirical_quantile([1,2,3,100],.9),100)
        np.testing.assert_allclose(promise('B2',np.array([10.,20,30]),np.array([-2,50,10]),np.array([-5,5,100])),[10.000001,70,106])
        np.testing.assert_allclose(promise('B1',np.array([10.]),np.array([-2.])),[10.000001])
        m=FixedQuantiles(min_count=2).fit(['a','a','b'],[10,20,100])
        np.testing.assert_allclose(m.predict(['a','new','b'],[0,110,0]),[20,110.000001,100])
    def test_booster_roundtrip(self):
        d=inputs(); enc=FeatureEncoder().fit(d);x=enc.transform(d)
        cfg=json.loads(Path('config/baselines.json').read_text());cfg['max_rounds']=4
        m=fit_booster(x,np.arange(len(d))%20,enc.categorical,dict(num_leaves=7,min_data_in_leaf=5),cfg,'regression')
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'m.txt';m.save_model(str(p))
            np.testing.assert_array_equal(m.predict(x,num_threads=1),load_booster(p).predict(x,num_threads=1))

class CalibrationTests(unittest.TestCase):
    def test_exact_whole_me_floor_and_strict_24(self):
        rng=np.random.default_rng(12);n=300
        g=np.array(['a']*270+['b']*30);b=rng.uniform(10,200,n);e=rng.uniform(1,80,n);y=rng.uniform(20,240,n)
        y[:3]=[100,124,125];b[:3]=100;e[:3]=0
        obj=ExactObjective(g,y,b,e)
        for a in [-240,-24,0,12,240]:
            for c in [-240,0,240]:
                ds={'a':a,'b':c};p=np.maximum(b+np.array([ds[k] for k in g]),e+1e-6)
                self.assertAlmostEqual(obj.score(ds),official_metrics(g,y,p)['A'],places=9)
        # Opposite provider biases cancel in global ME, not sum of group ME.
        self.assertAlmostEqual(ExactObjective(['a','b'],[50,100],[100,50],[0,0]).score({'a':0,'b':0}),935.)
    def test_calibration_negative_fallback_and_no_worse_than_zero(self):
        g=np.array(['a']*200+['b']*2);y=np.ones(202)*100;b=np.ones(202)*200;e=np.ones(202)
        cfg=json.loads(Path('config/baselines.json').read_text())['calibration']
        m=JointCalibrator(cfg).fit(g,y,b,e)
        self.assertLess(m.offsets['a'],0)
        self.assertEqual(m.offsets['b'],-100)
        self.assertLessEqual(official_metrics(g,y,m.predict(g,b,e))['A'],official_metrics(g,y,b)['A'])
        np.testing.assert_allclose(m.predict(['unknown'],[200],[1]),[100])
    def test_supervision_cutoff_and_id_isolation(self):
        d=pd.DataFrame(dict(pkg_no=['x'],sign_time=pd.to_datetime(['2026-09-01']),y_total_hours=[100.]))
        with self.assertRaises(ValueError):validate_supervision(d,'2026-09-01',set())
        with self.assertRaises(ValueError):validate_supervision(d,'2026-09-02',{'x'})
        validate_supervision(d,'2026-09-02',{'z'})
    def test_f3_runner_guard_before_any_io(self):
        with self.assertRaises(PermissionError):run('F3','forbidden',cache='does-not-exist')

if __name__=='__main__': unittest.main()

class FloatingBoundaryTests(unittest.TestCase):
    def test_official_arithmetic_at_residual_threshold(self):
        for b,y,shift in [(175.28374036443375,37.86883170916909,0),(232.26456722390466,119.26727107636314,24)]:
            delta=y-b-shift
            actual=official_metrics(['a'],[y],[max(b+delta,1e-6)])['A']
            self.assertAlmostEqual(ExactObjective(['a'],[y],[b],[0]).score({'a':delta}),actual,places=9)
