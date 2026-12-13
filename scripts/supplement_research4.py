"""Add a separate recoverability sidecar for pre-fix risk metadata; never overwrite runs."""
import sys,json
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from f4.data import open_cache,dump,sha256_file
from f4.research4 import RiskAdjustment
from f4.splits import predicates,load_config
from f4.scoring import guard_fold
from f4.baselines import load_inputs,load_labels
rid=sys.argv[1];path=ROOT/'runs'/rid;m=json.loads((path/'manifest.json').read_text());fold=m['fold'];guard_fold(fold)
out=ROOT/'reports/research4'/(rid+'_risk_restore.json')
if out.exists():raise FileExistsError(out)
con=open_cache(ROOT/'cache/data.duckdb',verify_sources=True);p=predicates(load_config()['folds'][fold]);q=load_inputs(con,p['calibration_14']);con.close();items={}
for model in ['B0','B2']:
 for dim in ['mode_category','shpp_chnl']:
  name=model+'_risk_'+dim;meta=dict(m['strategies'][name]['extra']);meta['seen']=q.loc[q.lgs_company_nm=='LSP_0004',dim].fillna('__MISSING__').astype(str).unique().tolist()
  obj=RiskAdjustment.from_metadata(meta)
  assert (obj.predict(q)==RiskAdjustment.from_metadata(obj.metadata()).predict(q)).all()
  items[name]=meta
dump(out,dict(base_manifest_sha256=sha256_file(path/'manifest.json'),purpose='Recover missing seen categories; parameters and predictions unchanged',items=items))
