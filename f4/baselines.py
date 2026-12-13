"""Reproducible development-only baseline runner; never unseals F3."""
import argparse
import gc
import hashlib
import json
import platform
import shutil
import sys
import time
import traceback
from pathlib import Path
import numpy as np
import pandas as pd
from .data import open_cache, prediction_inputs, dump, sha256_file
from .splits import load_config, predicates, summarize, EXPECTED
from .scoring import guard_fold, OFFICIAL
from .features import FeatureEncoder
from .models import FixedQuantiles, fit_booster, load_booster, promise
from .calibration import JointCalibrator, official_metrics

ROOT=Path(__file__).resolve().parents[1]

def validate_supervision(labels,cutoff,excluded_ids):
    if labels.pkg_no.duplicated().any():raise ValueError('Duplicate supervision IDs')
    if not (labels.sign_time < pd.Timestamp(cutoff)).all():raise ValueError('Label unavailable at cutoff')
    if set(labels.pkg_no)&set(excluded_ids):raise ValueError('Training/prediction ID overlap')
    if not np.isfinite(labels.y_total_hours).all():raise ValueError('Invalid target')


def id_hash(ids):return hashlib.sha256(''.join(str(x)+'\n' for x in sorted(ids)).encode()).hexdigest()


def load_inputs(con,where):
    return prediction_inputs(con,'train',where).fetchdf().sort_values('pkg_no').reset_index(drop=True)


def load_labels(con,where,ids=None):
    d=con.execute('SELECT pkg_no,sign_time,y_total_hours FROM train WHERE '+where).fetchdf().set_index('pkg_no')
    if ids is not None:d=d.loc[list(ids)]
    return d.reset_index()


def save_predictions(path,d,t):
    t=np.asarray(t,float)
    if len(t)!=len(d) or not np.isfinite(t).all() or (t<d.elapsed_hours.to_numpy()+1e-6).any():raise ValueError('Invalid promise')
    pd.DataFrame(dict(pkg_no=d.pkg_no,pred_hours=t)).to_csv(path,index=False,compression='gzip',float_format='%.17g')


def score_frame(d,labels,p,offsets=None):
    y=labels.set_index('pkg_no').loc[d.pkg_no].y_total_hours.to_numpy()
    r=official_metrics(d.lgs_company_nm,y,p)
    for k,g in r['groups'].items():g['offset']=float((offsets or {}).get(k,0.))
    r['by_date']={}
    dates=d.issue_time.dt.strftime('%Y-%m-%d').to_numpy()
    for day in sorted(set(dates)):
        mask=dates==day;r['by_date'][day]=official_metrics(d.lgs_company_nm.to_numpy()[mask],y[mask],p[mask])
    return r


def run(fold,run_id,smoke=False,cache=None):
    config=load_config();guard_fold(fold,config) # Must precede all artifact/cache/model operations.
    if '/' in run_id or run_id in ('','.','..'):raise ValueError('Unsafe run ID')
    out=ROOT/'runs'/run_id;out.mkdir(parents=True,exist_ok=False)
    started=time.time();manifest=dict(run_id=run_id,fold=fold,smoke=smoke,status='running',started=time.strftime('%Y-%m-%dT%H:%M:%S%z'),f3='sealed')
    def log(message):
        line=time.strftime('%H:%M:%S')+' '+message;print(line,flush=True)
        with (out/'run.log').open('a') as f:f.write(line+'\n')
    def persist():dump(out/'manifest.json',manifest)
    persist();con=None
    try:
        cfg=json.loads((ROOT/'config/baselines.json').read_text())
        if smoke:cfg['max_rounds']=cfg['smoke']['max_rounds']
        manifest.update(config=cfg,times=config['folds'][fold],python=sys.version,platform=platform.platform(),fingerprints={})
        paths=sorted(list((ROOT/'f4').glob('*.py'))+list((ROOT/'tests').glob('*.py'))+list((ROOT/'config').glob('*.json'))+list((ROOT/'scripts').glob('*.py'))+[ROOT/'requirements.lock.txt',ROOT/'docs/01_实验切分与信息边界.md',ROOT/'docs/03_实验协议.md',OFFICIAL])
        for path in paths:
            rel=str(path.relative_to(ROOT));manifest['fingerprints'][rel]=sha256_file(path)
            dest=out/'snapshot'/rel;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,dest)
        persist();log('Verifying original source SHA256 before experiment')
        con=open_cache(cache or ROOT/'cache/data.duckdb',verify_sources=True)
        con.execute('SET threads=4');con.execute("SET memory_limit='6GB'")
        manifest['source_metadata']=json.loads(con.execute('SELECT document FROM metadata').fetchone()[0])
        p=predicates(config['folds'][fold]);times=config['folds'][fold]
        keys=['inner_fit','inner_candidates','inner_known','base_fit','calibration_candidates','calibration_known','calibration_14','calibration_21','outer']
        manifest['memberships']={k:summarize(con,p[k]) for k in keys}
        for k in keys:
            if manifest['memberships'][k]['count']!=EXPECTED[fold][k]:raise ValueError('Frozen member count mismatch: '+k)
        if smoke:
            # One shared deterministic sampling predicate preserves subset relations.
            sample="pkg_no IN (SELECT pkg_no FROM train QUALIFY row_number() OVER (PARTITION BY CAST(issue_time AS DATE),lgs_company_nm ORDER BY pkg_no)<=%d)"%cfg['smoke']['per_day_provider']
            p={k:'('+v+') AND '+sample for k,v in p.items()}
            manifest['sample_memberships']={k:summarize(con,p[k]) for k in keys}
        memberships=manifest.get('sample_memberships',manifest['memberships'])
        manifest['availability']={}
        for target,denom in [('inner_known','inner_candidates'),('calibration_known','calibration_candidates'),('calibration_14','calibration_candidates')]:
            a=memberships[target];b=memberships[denom]
            manifest['availability'][target]=dict(known=a['count'],candidates=b['count'],fraction=a['count']/b['count'],by_provider={g:dict(known=a['by_provider'].get(g,0),candidates=n,fraction=a['by_provider'].get(g,0)/n) for g,n in b['by_provider'].items()})
        manifest['calibration_21']='not runnable: zero eligible rows; no earlier model queue'
        persist();log('Membership/source checks passed; fitting I candidates')
        train=load_inputs(con,p['inner_fit']);u=load_inputs(con,p['inner_candidates'])
        labels=load_labels(con,p['inner_fit'],train.pkg_no);known=load_labels(con,p['inner_known'])
        validate_supervision(labels,times['I'],set(u.pkg_no));validate_supervision(known,times['B'],set(train.pkg_no))
        known_idx=pd.Index(u.pkg_no).get_indexer(known.pkg_no)
        if (known_idx<0).any():raise ValueError('Unknown selection ID')
        y=labels.y_total_hours.to_numpy()-train.elapsed_hours.to_numpy()
        uy=known.y_total_hours.to_numpy()-u.iloc[known_idx].elapsed_hours.to_numpy()
        enc=FeatureEncoder().fit(train);enc.save(out/'encoder_I.json');x=enc.transform(train);ux=enc.transform(u)
        selections={};candidate_records=[];training_seconds={k:dict(inner=0.,base=0.) for k in ['B0','B1','B2']}
        t=time.time();b0=FixedQuantiles().fit(train.lgs_company_nm,labels.y_total_hours)
        training_seconds['B0']['inner']=time.time()-t;b0.save(out/'B0_I.json')
        up=b0.predict(u.lgs_company_nm,u.elapsed_hours);save_predictions(out/'B0_U_raw.csv.gz',u,up)
        candidate_records.append(dict(baseline='B0',score_known=official_metrics(u.iloc[known_idx].lgs_company_nm,known.y_total_hours,up[known_idx])))
        for kind in ['B1','B2']:
            options=[]
            for index,candidate in enumerate(cfg['candidates']):
                models=[];rounds=[];t=time.time()
                for alpha in ([None] if kind=='B1' else [.9,.97]):
                    model=fit_booster(x,y,enc.categorical,candidate,cfg,'regression' if kind=='B1' else 'quantile',alpha,valid=(ux.iloc[known_idx],uy))
                    best=model.best_iteration or model.current_iteration();rounds.append(best)
                    path=out/f'{kind}_I_candidate{index}_{alpha}.txt';model.save_model(str(path),num_iteration=best)
                    np.testing.assert_array_equal(model.predict(ux.iloc[:100],num_iteration=best,num_threads=cfg['num_threads']),load_booster(path).predict(ux.iloc[:100],num_threads=cfg['num_threads']))
                    models.append(model.predict(ux,num_iteration=best,num_threads=cfg['num_threads']))
                duration=time.time()-t;training_seconds[kind]['inner']+=duration
                up=promise(kind,u.elapsed_hours,*models);save_predictions(out/f'{kind}_U_candidate{index}_raw.csv.gz',u,up)
                score=official_metrics(u.iloc[known_idx].lgs_company_nm,known.y_total_hours,up[known_idx])
                item=dict(baseline=kind,index=index,params=candidate,rounds=rounds,score_known=score,seconds=duration)
                options.append(item);candidate_records.append(item)
                dump(out/'candidates.json',candidate_records);log(f'{kind} candidate {index}: rounds={rounds}, U_known A={score["A"]:.4f}')
            selections[kind]=min(options,key=lambda a:(a['score_known']['A'],a['params']['num_leaves']))
        manifest['selection']=selections;persist();dump(out/'candidates.json',candidate_records)
        del train,u,labels,known,x,ux,enc,y,uy,models,up,b0,model;gc.collect()
        log('Refitting on full legal L_B; Q and V will share identical B model')
        train=load_inputs(con,p['base_fit']);q=load_inputs(con,p['calibration_candidates']);v=load_inputs(con,p['outer'])
        labels=load_labels(con,p['base_fit'],train.pkg_no)
        train_ids=set(train.pkg_no);validate_supervision(labels,times['B'],set(q.pkg_no)|set(v.pkg_no))
        enc=FeatureEncoder().fit(train);enc.save(out/'encoder_B.json')
        x=enc.transform(train);qx=enc.transform(q);vx=enc.transform(v)
        y=labels.y_total_hours.to_numpy()-train.elapsed_hours.to_numpy();raw={}
        t=time.time();b0=FixedQuantiles().fit(train.lgs_company_nm,labels.y_total_hours)
        training_seconds['B0']['base']=time.time()-t;b0.save(out/'B0_B.json')
        raw['B0']=(b0.predict(q.lgs_company_nm,q.elapsed_hours),b0.predict(v.lgs_company_nm,v.elapsed_hours))
        np.testing.assert_array_equal(raw['B0'][1][:100],FixedQuantiles.load(out/'B0_B.json').predict(v.lgs_company_nm[:100],v.elapsed_hours[:100]))
        for kind in ['B1','B2']:
            qp=[];vp=[];selection=selections[kind]
            for j,alpha in enumerate([None] if kind=='B1' else [.9,.97]):
                t=time.time();m=fit_booster(x,y,enc.categorical,selection['params'],cfg,'regression' if kind=='B1' else 'quantile',alpha,rounds=selection['rounds'][j])
                training_seconds[kind]['base']+=time.time()-t
                path=out/f'{kind}_B_{alpha}.txt';m.save_model(str(path))
                qpred=m.predict(qx,num_threads=cfg['num_threads']);vpred=m.predict(vx,num_threads=cfg['num_threads'])
                np.testing.assert_array_equal(vpred[:1000],load_booster(path).predict(FeatureEncoder.load(out/'encoder_B.json').transform(v.iloc[:1000]),num_threads=cfg['num_threads']))
                qp.append(qpred);vp.append(vpred)
                log(f'{kind} B model alpha={alpha} trained and reload verified')
            raw[kind]=(promise(kind,q.elapsed_hours,*qp),promise(kind,v.elapsed_hours,*vp))
        for kind,(qt,vt) in raw.items():
            save_predictions(out/f'{kind}_Q_raw.csv.gz',q,qt);save_predictions(out/f'{kind}_V_raw.csv.gz',v,vt)
        manifest['raw_predictions_saved_before_outer_truth']=True;manifest['training_seconds']=training_seconds;persist()
        del x,qx,vx,train,labels,y,m,enc;gc.collect()
        # Only legal Q labels are opened for calibration. No future Q truth is loaded.
        log('Saved all raw predictions; fitting out-of-sample calibration')
        calibration_labels={k:load_labels(con,p['calibration_known' if k=='all' else 'calibration_14']) for k in ['all','14']}
        calibrated={};calibration_records={}
        for kind,(qt,vt) in raw.items():
            calibrated[kind]={};calibration_records[kind]={}
            for strategy,known in calibration_labels.items():
                validate_supervision(known,times['C'],train_ids)
                idx=pd.Index(q.pkg_no).get_indexer(known.pkg_no)
                if (idx<0).any():raise ValueError('Calibration ID not predicted')
                sub=q.iloc[idx];cal=JointCalibrator(cfg['calibration'],cfg['epsilon']).fit(sub.lgs_company_nm,known.y_total_hours,qt[idx],sub.elapsed_hours)
                vcal=cal.predict(v.lgs_company_nm,vt,v.elapsed_hours);qcal=cal.predict(q.lgs_company_nm,qt,q.elapsed_hours)
                calibrated[kind][strategy]=vcal;calibration_records[kind][strategy]=cal.diagnostics
                dump(out/f'{kind}_calibration_{strategy}.json',cal.diagnostics)
                save_predictions(out/f'{kind}_V_{strategy}.csv.gz',v,vcal);save_predictions(out/f'{kind}_Q_{strategy}.csv.gz',q,qcal)
                log(f'{kind} calibration {strategy}: optimization-only A={cal.diagnostics["optimization_only"]["A"]:.4f}')
        # All outer predictions are on disk before truth access; late sign times are retained.
        manifest['all_predictions_saved_before_outer_truth']=True
        manifest['prediction_sha256']={path.name:sha256_file(path) for path in sorted(out.glob('*.csv.gz'))};persist()
        truth=load_labels(con,p['outer'],v.pkg_no)
        results={}
        for kind,(_,vt) in raw.items():
            results[kind]={'raw':score_frame(v,truth,vt)}
            for strategy,pred in calibrated[kind].items():results[kind][strategy]=score_frame(v,truth,pred,calibration_records[kind][strategy]['offsets'])
            log(kind+' outer A: '+', '.join(k+'='+format(r['A'],'.4f') for k,r in results[kind].items()))
        dump(out/'results.json',results)
        manifest.update(status='success',finished=time.strftime('%Y-%m-%dT%H:%M:%S%z'),elapsed_seconds=time.time()-started,model_reload_exact=True,
            outer_late_sign_count=int((truth.sign_time>=pd.Timestamp(times['E'])).sum()),artifacts={path.name:sha256_file(path) for path in sorted(out.iterdir()) if path.is_file() and path.name not in ['manifest.json','run.log']})
        persist();log('SUCCESS '+run_id);return results
    except BaseException as exc:
        manifest.update(status='failed',error=str(exc),traceback=traceback.format_exc(),elapsed_seconds=time.time()-started);persist();log('FAILED '+str(exc));raise
    finally:
        if con is not None:con.close()


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--fold',required=True,choices=['F1','F2','F3']);ap.add_argument('--run-id',required=True);ap.add_argument('--smoke',action='store_true')
    args=ap.parse_args();run(args.fold,args.run_id,args.smoke)

if __name__=='__main__':main()
