"""Re-read the two locked F3 files; verify membership, sources and official scores."""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from f4.acceptance6 import authorize,verify_hashes,STRATEGIES,verdict
from f4.data import open_cache,dump,sha256_file
from f4.baselines import id_hash
from f4.splits import summarize,predicates
from f4.scoring import validate_predictions
from f4.calibration import official_metrics
from f4.models import FixedQuantiles
from f4.research5 import OffsetRule,fit_where,block_where,tail_rule

def verify(run_id):
 reg,frozen,lock=authorize(ROOT);out=ROOT/'reports/research6';d=ROOT/'runs'/run_id
 state=json.loads((out/'execution_state.json').read_text())
 if not state['exposed'] or state['run_id']!=run_id:raise PermissionError('Only the exposed locked prediction can be rescored')
 m=json.loads((d/'manifest.json').read_text());r=json.loads((d/'prediction_receipt.json').read_text())
 assert m['fold']=='F3' and m['strategies']==STRATEGIES and r['lock_sha256']==sha256_file(out/'acceptance_lock.json')
 assert sha256_file(d/'prediction_receipt.json')==m['prediction_receipt_sha256']
 assert r['saved_at']<m['score_started_at'] and r['saved_at']<state['score_started_at']
 verify_hashes(d,m['artifacts']);verify_hashes(d/'snapshot',m['fingerprints']);verify_hashes(ROOT,json.loads((out/'prior_hashes.json').read_text()))
 con=open_cache(ROOT/'cache/data.duckdb',verify_sources=True);cfg=frozen['config'];times=m['times'];checks=[]
 member=summarize(con,predicates(times)['outer']);assert member==m['memberships']['V']
 truth=con.execute('SELECT pkg_no,issue_time,lgs_company_nm,elapsed_hours,y_total_hours FROM train WHERE '+member['predicate']).fetchdf()
 assert len(truth)==reg['expected_outer_n'];results={};arrays={};expected=json.loads((d/'results.json').read_text())
 for name in STRATEGIES:
  pr=r['predictions'][name];assert sha256_file(d/pr['file'])==pr['sha256']
  pred=pd.read_csv(d/pr['file'],dtype={'pkg_no':str},float_precision='round_trip');validate_predictions(truth.pkg_no.tolist(),pred.to_dict('records'))
  x=truth.merge(pred,on='pkg_no',validate='one_to_one');assert (x.pred_hours>=x.elapsed_hours+cfg['epsilon']).all()
  got=official_metrics(x.lgs_company_nm,x.y_total_hours,x.pred_hours)
  errors={k:abs(got[k]-expected[name][k]) for k in ['A','B','ME','pen_ontime','pen_severe','pred_mean','true_mean','MAE']};assert max(errors.values())<1e-8
  for g,stats in got['groups'].items():
   for k in ['n','ontime_rate','severe_rate']:assert abs(stats[k]-expected[name]['groups'][g][k])<1e-12
  got['by_date']={}
  for date,day in x.groupby(x.issue_time.dt.strftime('%Y-%m-%d')):
   dm=official_metrics(day.lgs_company_nm,day.y_total_hours,day.pred_hours);got['by_date'][date]=dm
   for k in ['A','B','ME','pen_ontime','pen_severe','pred_mean','true_mean','MAE']:assert abs(dm[k]-expected[name]['by_date'][date][k])<1e-8
  results[name]=got;arrays[name]=x.pred_hours.to_numpy();checks.append(dict(strategy=name,n=len(x),id_sha256=id_hash(x.pkg_no),max_error=max(errors.values()),status='passed'))
 other=truth.lgs_company_nm.to_numpy()!=cfg['tail']['provider'];np.testing.assert_array_equal(arrays['C_old'][other],arrays['C_old_tail'][other])
 sources=[]
 for cut,meta in m['models'].items():
  actual=summarize(con,fit_where(cut));assert actual==meta['membership']
  sources.append(dict(cutoff=cut,fit_n=actual['count'],id_sha256=actual['id_sha256'],status='passed'))
 # Reconstruct raw OOS predictions from saved models without fitting.
 for dataset,file in [('Q14','Q14_raw.csv.gz'),('H','H_fresh_raw.csv.gz')]:
  frame=con.execute('SELECT pkg_no,issue_time,lgs_company_nm,elapsed_hours FROM train WHERE '+m['memberships'][dataset]['predicate']).fetchdf()
  pred=pd.read_csv(d/file,dtype={'pkg_no':str},float_precision='round_trip');x=frame.merge(pred,on='pkg_no',validate='one_to_one');assert len(x)==len(pred)
  if dataset=='Q14':
   assert len(x)==len(frame);blocks=[dict(start=times['B'],end=str(pd.Timestamp(times['C'])-pd.Timedelta(days=14)),fit={'status':'success'})]
  else:blocks=m['history_blocks']
  for block in blocks:
   subset=x[(x.issue_time>=pd.Timestamp(block['start']))&(x.issue_time<pd.Timestamp(block['end']))]
   if block['fit']['status']!='success':assert not len(subset);continue
   if not len(subset):continue
   model=FixedQuantiles.load(d/('B0_'+pd.Timestamp(block['start']).strftime('%Y%m%d')+'.json'))
   np.testing.assert_array_equal(model.predict(subset.lgs_company_nm,subset.elapsed_hours),subset.pred_hours.to_numpy())
 old=OffsetRule.load(d/'old_rule.json');model=FixedQuantiles.load(d/('B0_'+pd.Timestamp(times['C']).strftime('%Y%m%d')+'.json'))
 vc=model.predict(truth.lgs_company_nm,truth.elapsed_hours);np.testing.assert_array_equal(old.predict(truth.lgs_company_nm,vc,truth.elapsed_hours),arrays['C_old'])
 # Tail evidence is joined only to sign<C, never eventual H truth.
 hpred=pd.read_csv(d/'H_fresh_raw.csv.gz',dtype={'pkg_no':str},float_precision='round_trip')
 legal=con.execute('SELECT pkg_no,issue_time,lgs_company_nm,elapsed_hours,y_total_hours FROM train WHERE '+m['memberships']['H']['predicate']+f" AND sign_time < TIMESTAMP '{times['C']}'").fetchdf()
 hk=legal.merge(hpred,on='pkg_no',validate='one_to_one');assert id_hash(hk.pkg_no)==m['calibration']['H_known_id_sha256']
 tail=tail_rule(hk,hk.y_total_hours,old.predict(hk.lgs_company_nm,hk.pred_hours,hk.elapsed_hours),cfg['tail']);assert tail==json.loads((d/'tail_rule.json').read_text())
 offsets=old.offsets.copy();g=tail['provider'];offsets[g]=offsets.get(g,old.fallback)+tail['amount']
 np.testing.assert_array_equal(OffsetRule(offsets,old.fallback,old.epsilon).predict(truth.lgs_company_nm,vc,truth.elapsed_hours),arrays['C_old_tail'])
 conclusion=verdict(results['C_old'],results['C_old_tail'],cfg['gates'],reg['tail_target'])
 saved_verdict=json.loads((d/'verdict.json').read_text());assert conclusion['classification']==saved_verdict['classification'] and abs(conclusion['delta_A']-saved_verdict['delta_A'])<1e-8
 con.close();dump(out/'independent_results.json',results);dump(out/'score_audit.json',checks);dump(out/'source_audit.json',sources)
 dump(out/'prior_unchanged.json',dict(status='passed',files=len(json.loads((out/'prior_hashes.json').read_text()))))
 dump(out/'tail_reconstruction.json',dict(status='passed',known_n=len(hk),tail=tail,other_providers_exact=True))
 print('Verified two locked complete predictions and',len(sources),'model sources; max score error',max(x['max_error'] for x in checks))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--run-id',required=True);a=p.parse_args();verify(a.run_id)
