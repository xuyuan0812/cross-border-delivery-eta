"""Rebuild goal-4 tables from completed run artifacts (never trains or scores F3)."""
import argparse,json,sys
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from f4.data import dump,sha256_file
from f4.scoring import guard_fold

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--f1',default='g4-F1-v1');ap.add_argument('--f2',default='g4-F2-v1');a=ap.parse_args()
 out=ROOT/'reports/research4';out.mkdir(exist_ok=True,parents=True)
 rows=[];groups=[];days=[];coverage=[];models=[];checks=[]
 for fold,rid in [('F1',a.f1),('F2',a.f2)]:
  guard_fold(fold);path=ROOT/'runs'/rid;m=json.loads((path/'manifest.json').read_text());assert m['status']=='success' and m['fold']==fold and not m['smoke']
  for name,h in m['artifacts'].items():assert sha256_file(path/name)==h,(rid,name)
  for name,h in m['fingerprints'].items():assert sha256_file(path/'snapshot'/name)==h,(rid,name)
  r=json.loads((path/'results.json').read_text())
  for name,s in r.items():
   meta=m['strategies'][name]
   rows.append(dict(fold=fold,run_id=rid,strategy=name,**{k:s[k] for k in ['A','B','ME','pen_ontime','pen_severe','pred_mean','true_mean','MAE','n']},residual_q90=s['residual']['q90'],residual_q97=s['residual']['q97'],calibration_n=meta.get('calibration_n',0),model_cutoff=meta['model_cutoff'],offline=meta.get('offline',False)))
   for g,stat in s['groups'].items():groups.append(dict(fold=fold,strategy=name,provider=g,**stat))
   for date,stat in s['by_date'].items():days.append(dict(fold=fold,strategy=name,date=date,**{k:v for k,v in stat.items() if k!='groups'}))
   for g,n in meta.get('counts',{}).items():coverage.append(dict(fold=fold,strategy=name,provider=g,known_n=n,candidate_n=m['memberships']['calibration_candidates']['by_provider'].get(g,0)))
  for tag,meta in m['models'].items():models.append(dict(fold=fold,tag=tag,metadata=meta))
  checks.append(dict(fold=fold,run_id=rid,artifacts=len(m['artifacts']),max_score_error=max(json.loads((path/'score_recheck.json').read_text()).values()),status='passed'))
 frame=pd.DataFrame(rows);frame.to_csv(out/'comparison.csv',index=False)
 pd.DataFrame(groups).to_csv(out/'providers.csv',index=False);pd.DataFrame(days).to_csv(out/'dates.csv',index=False);pd.DataFrame(coverage).to_csv(out/'coverage.csv',index=False)
 dump(out/'model_records.json',models);dump(out/'artifact_audit.json',checks)
 for part,match in [('maturity',r'_R0_(?:all|14)$|_m(?:10|12|15)$'),('migration',r'_R[123]|_R0_(raw|14)$'),('risk',r'_risk_|_R0_14$'),('inner',r'^B2_.*(?:fixed|age6|R0_raw|R0_14)')]:
  frame[frame.strategy.str.contains(match,regex=True)].to_csv(out/(part+'.csv'),index=False)
 print(frame[['fold','strategy','A','ME','pen_ontime','pen_severe']].to_string(index=False))
if __name__=='__main__':main()
