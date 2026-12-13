import hashlib,json,sys
from pathlib import Path
root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root))
from f4.data import dump,sha256_file
from f4.models import load_booster
import pandas as pd
selected={'F1':'full-F1-v2','F2':'full-F2-v1'}
registry=json.loads((root/'reports/baselines/run_registry.json').read_text())
registry['smoke-v2']['status']='success'
audit={'runs':{},'f3_sealed':True}
for fold,rid in selected.items():
 p=root/'runs'/rid;m=json.loads((p/'manifest.json').read_text())
 assert m['status']=='success' and m['fold']==fold and not m['smoke']
 assert m['all_predictions_saved_before_outer_truth'] and m['raw_predictions_saved_before_outer_truth']
 assert m['model_reload_exact']
 for rel,h in m['fingerprints'].items():
  assert sha256_file(p/'snapshot'/rel)==h,(rid,rel)
  if rel.startswith('f4/') or rel in ['config/experiment.json','config/baselines.json','requirements.lock.txt']:
   assert sha256_file(root/rel)==h,(rid,rel,'working code changed')
 for name,h in m['artifacts'].items():assert sha256_file(p/name)==h,(rid,name)
 for name,h in m['prediction_sha256'].items():assert sha256_file(p/name)==h,(rid,name)
 features=load_booster(p/'B1_B_None.txt').feature_name();assert len(features)==28
 registry[rid]={'status':'success_final','fold':fold,'outer_n':m['memberships']['outer']['count'],'seconds':m['elapsed_seconds']}
 audit['runs'][rid]={'snapshot_files_verified':len(m['fingerprints']),'artifacts_verified':len(m['artifacts']),'prediction_files_verified':len(m['prediction_sha256']),'features':features,'status':'passed'}
for name,n in [('comparison',18),('providers',144),('dates',90),('coverage',48)]:
 assert len(pd.read_csv(root/f'reports/baselines/{name}.csv'))==n,(name,n)
checks=json.loads((root/'reports/baselines/artifact_score_verification.json').read_text());assert len(checks)==18
assert max(x['max_roundtrip_metric_error'] for x in checks)<1e-8
audit['max_prediction_roundtrip_score_error']=max(x['max_roundtrip_metric_error'] for x in checks)
meta=json.loads((root/'config/native_dependency.json').read_text());assert sha256_file(root/'.venv/native/libomp.dylib')==meta['library_sha256']
audit['native_runtime_sha256_verified']=True
for p in (root/'runs').iterdir():
 m=json.loads((p/'manifest.json').read_text());assert m['fold'] in ['F1','F2']
 assert not list(p.glob('*F3*'))
dump(root/'reports/baselines/run_registry.json',registry)
dump(root/'reports/baselines/final_artifact_audit.json',audit)
print(json.dumps(audit,indent=2))
