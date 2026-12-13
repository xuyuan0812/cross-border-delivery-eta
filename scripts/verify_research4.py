"""Independently verify every final goal-4 prediction against complete outer truth."""
import json,sys
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from f4.data import open_cache,sha256_file,dump
from f4.splits import load_config,predicates,EXPECTED
from f4.scoring import guard_fold,validate_predictions
from f4.calibration import official_metrics
out=ROOT/'reports/research4';checks=[];con=open_cache(ROOT/'cache/data.duckdb',verify_sources=True);config=load_config()
for fold in ['F1','F2']:
 guard_fold(fold,config);p=predicates(config['folds'][fold]);truth=con.execute('SELECT pkg_no,lgs_company_nm,elapsed_hours,y_total_hours FROM train WHERE '+p['outer']).fetchdf();assert len(truth)==EXPECTED[fold]['outer']
 for rid,state in [('g4-'+fold+'-v1',False),('g4-state-'+fold+'-v1',True)]:
  path=ROOT/'runs'/rid;m=json.loads((path/'manifest.json').read_text());assert m['status']=='success' and not m['smoke'] and m['fold']==fold
  for name,h in m['artifacts'].items():assert sha256_file(path/name)==h,(rid,name)
  for name,h in m['fingerprints'].items():assert sha256_file(path/'snapshot'/name)==h,(rid,name)
  results=json.loads((path/'results.json').read_text())
  for name,expected in results.items():
   pred=pd.read_csv(path/(name+'_V.csv.gz'),dtype={'pkg_no':str},float_precision='round_trip')
   validate_predictions(truth.pkg_no.tolist(),pred.to_dict('records'));joined=truth.merge(pred,on='pkg_no',validate='one_to_one');assert (joined.pred_hours>=joined.elapsed_hours+1e-6).all()
   got=official_metrics(joined.lgs_company_nm,joined.y_total_hours,joined.pred_hours);errors={k:abs(got[k]-expected[k]) for k in ['A','B','ME','pen_ontime','pen_severe','pred_mean','MAE']};assert max(errors.values())<1e-8
   checks.append(dict(fold=fold,run=rid,strategy=name,n=len(joined),max_error=max(errors.values()),status='passed'))
  if not state:
   for k in ['inner_fit','inner_candidates','inner_known','base_fit','calibration_candidates','calibration_known','calibration_14','outer']:assert m['memberships'][k]['count']==EXPECTED[fold][k],(rid,k)
   for tag,meta in m['models'].items():
    assert meta['model_reload_exact'] and meta['prediction_reload_exact']
    assert meta['max_issue_time']<meta['cutoff']
    if not meta['offline']:assert meta['future_sign_count']==0
    else:assert '_R3' in tag
    if '_B_fixed' in tag:
     n=int(tag.split('fixed')[1]);assert meta['requested_rounds']==[n,n]
 # Diagnostic hashes are a separate, non-training information channel.
 dp=ROOT/'reports'/('g4-diagnostics-'+fold+'-v1');dm=json.loads((dp/'manifest.json').read_text());assert dm['status']=='success' and dm['fold']==fold
 for name,h in dm['artifacts'].items():assert sha256_file(dp/name)==h,(fold,name)
con.close();dump(out/'independent_prediction_audit.json',checks)
print('Verified',len(checks),'complete outer predictions; maximum error',max(x['max_error'] for x in checks))
