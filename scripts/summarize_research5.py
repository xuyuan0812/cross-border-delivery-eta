"""Summarize registered goal-5 runs and apply the frozen selection gates."""
import argparse
import json
import sys
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from f4.data import dump
from f4.research5 import decide

def main():
 p=argparse.ArgumentParser();p.add_argument('--f1',default='g5-F1-v1');p.add_argument('--f2',default='g5-F2-v1');p.add_argument('--out',default='reports/research5');a=p.parse_args()
 out=ROOT/a.out;out.mkdir(parents=True,exist_ok=True)
 overall=[];providers=[];dates=[];coverage=[];clocks=[];models=[];composition=[];allresults={};configs=[];registry=[]
 for fold,rid in [('F1',a.f1),('F2',a.f2)]:
  d=ROOT/'runs'/rid;m=json.loads((d/'manifest.json').read_text());assert m['status']=='success' and not m['smoke'] and m['fold']==fold
  results=json.loads((d/'results.json').read_text());allresults[fold]=results;configs.append(m['config'])
  for name,r in results.items():
   common=dict(fold=fold,run_id=rid,strategy=name);overall.append(dict(common,**{k:v for k,v in r.items() if k not in ['groups','by_date']}))
   for g,stats in r['groups'].items():providers.append(dict(common,provider=g,**stats))
   for day,stats in r['by_date'].items():
    dates.append(dict(common,date=day,**{k:v for k,v in stats.items() if k!='groups'},tail_0004_severe=stats['groups'].get('LSP_0004',{}).get('severe_rate')))
   sm=m['strategies'][name];clocks.append(dict(common,**{k:v for k,v in sm.items() if k!='offsets'},H_known=m['calibration']['known_n'],H_candidates=m['calibration']['candidate_n']))
  coverage.extend(dict(fold=fold,**r) for r in json.loads((d/'coverage.json').read_text()))
  composition.extend(dict(fold=fold,**r) for r in json.loads((d/'composition.json').read_text()))
  for cut,meta in m['models'].items():models.append(dict(fold=fold,cutoff=cut,n=meta['membership']['count'],id_sha256=meta['membership']['id_sha256'],reused_from=meta['reused_from'],seconds=meta['fit_seconds']))
 assert configs[0]==configs[1]
 decision=decide(allresults,configs[0]['gates']);dump(out/'selection.json',decision)
 for name,rows in [('comparison',overall),('providers',providers),('dates',dates),('coverage',coverage),('information_clocks',clocks),('models',models),('composition',composition)]:pd.DataFrame(rows).to_csv(out/(name+'.csv'),index=False)
 for path in sorted((ROOT/'runs').glob('g5-*/manifest.json')):
  m=json.loads(path.read_text());registry.append(dict(run_id=m['run_id'],fold=m['fold'],smoke=m['smoke'],status=m['status'],error=m.get('error'),elapsed_seconds=m.get('elapsed_seconds')))
 dump(out/'run_registry.json',registry)
 selected=decision['selected'];cfg=configs[0]
 freeze=dict(status='development_candidate_only_F3_sealed',selected=selected,config=cfg,
   feature_inputs=['lgs_company_nm','elapsed_hours'],pkg_no='join only',training='issue<cutoff and sign<cutoff, expanding from file start',
   calibration='registered strategy '+selected,models='provider empirical inverse-CDF max(Q90,Q97-24); group n<100/unknown -> same-fit global',
   selected_runs=dict(F1=a.f1,F2=a.f2),needs_separate_F3_authorization=True,final_full_label_training_validated=False)
 dump(out/'candidate_freeze.json',freeze)
 print(pd.DataFrame(overall)[['fold','strategy','A','ME','pen_ontime','pen_severe']].to_string(index=False));print('Selected:',selected)
if __name__=='__main__':main()
