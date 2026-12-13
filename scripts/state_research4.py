import argparse,json,sys,time,traceback,shutil
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from f4.data import open_cache,dump,sha256_file
from f4.splits import load_config,predicates,summarize
from f4.scoring import guard_fold
from f4.baselines import load_inputs,load_labels,save_predictions,score_frame
from f4.research4 import RiskAdjustment,read_prediction
from f4.calibration import JointCalibrator,official_metrics
ap=argparse.ArgumentParser();ap.add_argument('--fold',required=True);ap.add_argument('--run-id',required=True);ap.add_argument('--smoke',action='store_true');a=ap.parse_args();config=load_config();guard_fold(a.fold,config)
out=ROOT/'runs'/a.run_id;out.mkdir(exist_ok=False);m=dict(fold=a.fold,run_id=a.run_id,status='running',smoke=a.smoke,config=dict(provider='LSP_0004',dimension='shpp_prvn_nm',top_k=3,min_count=200,shrink=1000,clip_hours=48),started=time.time());dump(out/'manifest.json',m)
con=None
try:
 con=open_cache(ROOT/'cache/data.duckdb',verify_sources=True);p=predicates(config['folds'][a.fold]);base=ROOT/'runs'/({'F1':'full-F1-v2','F2':'full-F2-v1'}[a.fold]);bc=json.loads((ROOT/'config/baselines.json').read_text())
 m.update(times=config['folds'][a.fold],base_manifest_sha256=sha256_file(base/'manifest.json'),source_metadata=json.loads(con.execute('select document from metadata').fetchone()[0]),fingerprints={})
 for path in list((ROOT/'f4').glob('*.py'))+[Path(__file__),ROOT/'docs/04_实验协议.md',ROOT/'config/baselines.json']:
  rel=path.relative_to(ROOT);dest=out/'snapshot'/rel;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,dest);m['fingerprints'][str(rel)]=sha256_file(path)
 if a.smoke:
  sample='pkg_no IN (SELECT pkg_no FROM train QUALIFY row_number() OVER(PARTITION BY CAST(issue_time AS DATE),lgs_company_nm ORDER BY pkg_no)<=30)'
  p={k:'('+v+') AND '+sample for k,v in p.items()}
 m['memberships']={k:summarize(con,p[k]) for k in ['calibration_14','outer','pool_B','pool_C']}
 q=load_inputs(con,p['calibration_14']);v=load_inputs(con,p['outer']);y=load_labels(con,p['calibration_14'],q.pkg_no).y_total_hours.to_numpy();preds={};metadata={}
 for kind in ['B0','B2']:
  qb=read_prediction(base/f'{kind}_Q_raw.csv.gz',q);vb=read_prediction(base/f'{kind}_V_raw.csv.gz',v)
  risk=RiskAdjustment('shpp_prvn_nm',m['config']).fit(q,y-qb);qr=np.maximum(qb+risk.predict(q),q.elapsed_hours+1e-6);vr=np.maximum(vb+risk.predict(v),v.elapsed_hours+1e-6)
  cal=JointCalibrator(bc['calibration']).fit(q.lgs_company_nm,y,qr,q.elapsed_hours);preds[kind]=cal.predict(v.lgs_company_nm,vr,v.elapsed_hours)
  metadata[kind]=dict(risk=risk.metadata(),calibration=cal.diagnostics);dump(out/f'{kind}_parameters.json',metadata[kind]);save_predictions(out/f'{kind}_V.csv.gz',v,preds[kind])
 m['predictions_saved_before_truth']=True;dump(out/'manifest.json',m);truth=load_labels(con,p['outer'],v.pkg_no);results={}
 for kind,t in preds.items():
  r=score_frame(v,truth,t,metadata[kind]['calibration']['offsets']);loaded=read_prediction(out/f'{kind}_V.csv.gz',v);np.testing.assert_array_equal(t,loaded);actual=official_metrics(v.lgs_company_nm,truth.y_total_hours,loaded);assert abs(actual['A']-r['A'])<1e-8
  results[kind]=r;print(a.fold,kind,r['A'],flush=True)
 dump(out/'results.json',results);m.update(status='success',elapsed_seconds=time.time()-m['started'],artifacts={p.name:sha256_file(p) for p in out.iterdir() if p.is_file() and p.name!='manifest.json'});dump(out/'manifest.json',m)
except BaseException as exc:
 m.update(status='failed',error=str(exc),traceback=traceback.format_exc());dump(out/'manifest.json',m);raise
finally:
 if con is not None:con.close()
