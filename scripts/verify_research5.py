"""Independent full-ID/file/official-score verification; no refitting or tuning."""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from f4.data import open_cache,sha256_file,dump
from f4.splits import load_config,predicates,summarize,EXPECTED
from f4.scoring import guard_fold,validate_predictions
from f4.calibration import official_metrics
from f4.models import FixedQuantiles
from f4.research5 import fit_where,OffsetRule,schedule
from f4.baselines import id_hash

def verify_history_stream(directory, manifest, rows, pred, kind):
 cfg=manifest['config'];sch=schedule(manifest['times']['C'],cfg)
 assert not pred.pkg_no.duplicated().any()
 assert len(pred)==manifest['H_supported']['count']
 assert id_hash(pred.pkg_no)==manifest['H_supported']['id_sha256']
 eligible=set();fixed_ok=str(sch['start']) in manifest['models']
 for info in manifest['history_blocks']:
  cut=pd.Timestamp(info['start']);end=pd.Timestamp(info['end'])
  block=rows[(rows.issue_time>=cut)&(rows.issue_time<end)]
  supported=info['model']['status']=='success' and fixed_ok
  if not supported:
   assert not set(block.pkg_no)&set(pred.pkg_no)
   continue
  eligible.update(block.pkg_no)
  x=block.merge(pred,on='pkg_no',validate='one_to_one')
  assert len(x)==len(block)
  used=sch['start'] if kind=='fixed' else cut
  model=FixedQuantiles.load(directory/('B0_'+used.strftime('%Y%m%d')+'.json'))
  np.testing.assert_array_equal(model.predict(x.lgs_company_nm,x.elapsed_hours),x.pred_hours.to_numpy())
 assert set(pred.pkg_no)==eligible
 return rows.merge(pred,on='pkg_no',validate='one_to_one')

def main():
 p=argparse.ArgumentParser();p.add_argument('--f1',default='g5-F1-v1');p.add_argument('--f2',default='g5-F2-v1');p.add_argument('--out',default='reports/research5');a=p.parse_args();out=ROOT/a.out
 old=json.loads((out/'prior_hashes.json').read_text())
 for name,h in old.items():assert sha256_file(ROOT/name)==h,name
 dump(out/'prior_unchanged.json',dict(files=len(old),status='passed'))
 con=open_cache(ROOT/'cache/data.duckdb',verify_sources=True);exp=load_config();checks=[];modelchecks=[]
 for fold,rid in [('F1',a.f1),('F2',a.f2)]:
  guard_fold(fold,exp);d=ROOT/'runs'/rid;m=json.loads((d/'manifest.json').read_text());cfg=m['config'];assert m['status']=='success' and not m['smoke'] and m['fold']==fold
  for name,h in m['artifacts'].items():assert sha256_file(d/name)==h,(rid,name)
  for name,h in m['fingerprints'].items():assert sha256_file(d/'snapshot'/name)==h,(rid,name)
  assert m['predictions_saved_before_scoring'] and m['H_predictions_saved_before_labels']
  truth=con.execute('SELECT pkg_no,lgs_company_nm,elapsed_hours,y_total_hours FROM train WHERE '+predicates(exp['folds'][fold])['outer']).fetchdf();assert len(truth)==EXPECTED[fold]['outer']
  results=json.loads((d/'results.json').read_text())
  for name,expected in results.items():
   pred=pd.read_csv(d/(name+'_V.csv.gz'),dtype={'pkg_no':str},float_precision='round_trip');validate_predictions(truth.pkg_no.tolist(),pred.to_dict('records'))
   x=truth.merge(pred,on='pkg_no',validate='one_to_one');assert (x.pred_hours>=x.elapsed_hours+cfg['epsilon']).all()
   got=official_metrics(x.lgs_company_nm,x.y_total_hours,x.pred_hours);err=max(abs(got[k]-expected[k]) for k in ['A','B','ME','pen_ontime','pen_severe','pred_mean','true_mean','MAE']);assert err<1e-8
   for g,stats in got['groups'].items():
    for k in ['n','ontime_rate','severe_rate']:assert abs(stats[k]-expected['groups'][g][k])<1e-12
   checks.append(dict(fold=fold,strategy=name,n=len(x),max_error=err,status='passed'))
  # Verify exact legal fit memberships and regenerate saved historical OOS predictions from saved models.
  for cut,meta in m['models'].items():
   actual=summarize(con,fit_where(cut));assert actual['id_sha256']==meta['membership']['id_sha256'] and actual['count']==meta['membership']['count']
   modelchecks.append(dict(fold=fold,cutoff=cut,n=actual['count'],status='passed'))
  h=m['memberships']['H']['predicate'];rows=con.execute('SELECT pkg_no,lgs_company_nm,elapsed_hours,issue_time FROM train WHERE '+h).fetchdf()
  for kind in ['fresh','fixed']:
   pred=pd.read_csv(d/('H_'+kind+'_raw.csv.gz'),dtype={'pkg_no':str},float_precision='round_trip')
   x=verify_history_stream(d,m,rows,pred,kind)
   cal=OffsetRule.load(d/(kind+'_rule.json'));assert np.isfinite(cal.predict(x.lgs_company_nm,x.pred_hours,x.elapsed_hours)).all()
 con.close();dump(out/'independent_score_audit.json',checks);dump(out/'model_source_audit.json',modelchecks)
 print('Verified',len(checks),'full outer predictions,',len(modelchecks),'legal model sources;',len(old),'prior files unchanged. Max error',max(x['max_error'] for x in checks))
if __name__=='__main__':main()
