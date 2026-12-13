"""Preregistered B0 refresh/calibration pairing; development F1/F2 only."""
import argparse
import json
import shutil
import subprocess
import time
import traceback
from pathlib import Path
import numpy as np
import pandas as pd
from .data import open_cache, dump, sha256_file
from .splits import load_config, predicates, summarize, EXPECTED
from .scoring import guard_fold, OFFICIAL, validate_predictions
from .baselines import load_inputs, load_labels, save_predictions, score_frame, id_hash
from .models import FixedQuantiles, empirical_quantile
from .calibration import JointCalibrator, official_metrics
from .research4 import read_prediction

ROOT = Path(__file__).resolve().parents[1]
ALLOWED = {'B_raw','B_old','M_raw','M_old','C_raw','C_old','B_fresh','M_fresh','C_fresh','C_fixed','B_old_tail','C_old_tail','C_fresh_tail'}


def validate_config(cfg):
    if set(cfg['strategies']) - ALLOWED or len(set(cfg['strategies'])) != len(cfg['strategies']):
        raise ValueError('Unregistered/duplicate candidate')
    if not set(cfg['references']) <= set(cfg['strategies']):
        raise ValueError('Missing references')
    if len(set(cfg['strategies']) - set(cfg['references'])) > min(12, cfg['max_new_candidates']):
        raise ValueError('Candidate budget exceeded')
    if not 0 < cfg['queue_end_days_before_C'] < cfg['queue_start_days_before_C']:
        raise ValueError('Invalid calibration queue')
    if cfg['refresh_days'] <= 0 or cfg['epsilon'] <= 0:
        raise ValueError('Invalid interval/floor')


def schedule(cutoff, cfg):
    c = pd.Timestamp(cutoff)
    start = c - pd.Timedelta(days=cfg['queue_start_days_before_C'])
    end = c - pd.Timedelta(days=cfg['queue_end_days_before_C'])
    cuts = pd.date_range(start, end, freq=str(cfg['refresh_days'])+'D', inclusive='left')
    return dict(start=start,end=end,middle=c-pd.Timedelta(days=cfg['middle_days_before_C']),
                blocks=[(t,min(t+pd.Timedelta(days=cfg['refresh_days']),end)) for t in cuts])


def validate_oos(d, cutoffs, label_cutoff, fit_ids):
    if d.pkg_no.duplicated().any() or set(d.pkg_no) & set(fit_ids):
        raise ValueError('Duplicate or in-sample calibration ID')
    if not (pd.to_datetime(d.issue_time).to_numpy() >= pd.to_datetime(cutoffs).to_numpy()).all():
        raise ValueError('Prediction precedes model availability')
    if not (d.sign_time < pd.Timestamp(label_cutoff)).all():
        raise ValueError('Future calibration label')


class OffsetRule:
    def __init__(self, offsets, fallback=0., epsilon=1e-6):
        self.offsets={str(k):float(v) for k,v in offsets.items()};self.fallback=float(fallback);self.epsilon=epsilon
    def predict(self, g, b, e):
        return np.maximum(np.asarray(b)+[self.offsets.get(str(k),self.fallback) for k in g],np.asarray(e)+self.epsilon)
    def save(self,path):
        dump(path,dict(offsets=self.offsets,fallback=self.fallback,epsilon=self.epsilon))
    @classmethod
    def load(cls,path):return cls(**json.loads(Path(path).read_text()))


def tail_rule(d, y, base, cfg):
    mask=d.lgs_company_nm.to_numpy()==cfg['provider'];n=int(mask.sum())
    days=int(d.loc[mask,'issue_time'].dt.normalize().nunique())
    result=dict(provider=cfg['provider'],n=n,dates=days,amount=0.,config=cfg,status='insufficient_support')
    if n >= cfg['min_count'] and days >= cfg['min_dates']:
        q=empirical_quantile(np.asarray(y)[mask]-np.asarray(base)[mask],cfg['quantile'])
        result.update(status='fitted',residual_quantile=q,
                      amount=float(np.clip(n/(n+cfg['shrink'])*max(0.,q-cfg['severe_hours']),0,cfg['clip_hours'])))
    return result


def decide(results, gates):
    folds=sorted(results);names=set.intersection(*(set(results[f]) for f in folds));out={}
    ref=[results[f]['C_old']['A'] for f in folds]
    for name in sorted(names):
        checks={}
        for fold in folds:
            r=results[fold]['C_old'];x=results[fold][name]
            checks[fold]=dict(delta_A=x['A']-r['A'],
                max_severe_increase=max(x['groups'][g]['severe_rate']-v['severe_rate'] for g,v in r['groups'].items()),
                max_ontime_decrease=max(v['ontime_rate']-x['groups'][g]['ontime_rate'] for g,v in r['groups'].items()))
        acceptable=all(c['delta_A']<=gates['max_A_increase']+1e-12 and c['max_severe_increase']<=gates['max_severe_increase']+1e-12 and c['max_ontime_decrease']<=gates['max_ontime_decrease']+1e-12 for c in checks.values())
        scores=[results[f][name]['A'] for f in folds];mean=float(np.mean(scores));worst=max(scores)
        out[name]=dict(checks=checks,acceptable=acceptable,mean_A=mean,worst_A=worst,
                       replace=bool(acceptable and mean<float(np.mean(ref)) and worst<max(ref)))
    eligible=[k for k,v in out.items() if v['replace']]
    selected=min(eligible,key=lambda k:(out[k]['mean_A'],out[k]['worst_A'],k)) if eligible else 'C_old'
    return dict(selected=selected,candidates=out,gates=gates,development_only=True)


def fit_where(cut):return f"issue_time < TIMESTAMP '{cut}' AND sign_time < TIMESTAMP '{cut}'"
def block_where(a,b):return f"issue_time >= TIMESTAMP '{a}' AND issue_time < TIMESTAMP '{b}'"


def model_for_cut(con, cut, cfg, sources, out, manifest):
    """Recover exact previous legal fit when possible; otherwise fit once."""
    cut=pd.Timestamp(cut);where=fit_where(cut);member=summarize(con,where)
    if member['count']<cfg['min_fit_count']:return None,dict(cutoff=str(cut),membership=member,status='insufficient_fit')
    before=time.perf_counter();reused=None
    for source in sources:
        if pd.Timestamp(source['cutoff'])==cut and source['membership']['id_sha256']==member['id_sha256']:
            model=FixedQuantiles.load(source['path'])
            if model.min_count==cfg['model_min_provider_count']:
                reused=source;break
    if reused is None:
        d=con.execute('SELECT pkg_no,lgs_company_nm,y_total_hours,issue_time,sign_time FROM train WHERE '+where).fetchdf()
        if not ((d.issue_time<cut)&(d.sign_time<cut)).all():raise ValueError('Illegal fit clock')
        model=FixedQuantiles(cfg['model_min_provider_count']).fit(d.lgs_company_nm,d.y_total_hours)
    name='B0_'+cut.strftime('%Y%m%d')+'.json';model.save(out/name)
    restored=FixedQuantiles.load(out/name)
    assert restored.groups==model.groups and restored.global_value==model.global_value
    meta=dict(cutoff=str(cut),membership=member,fit_seconds=time.perf_counter()-before,
              reused_from=None if reused is None else str(reused['path']),model=name,
              status='success',source_pool=where,model_reload_exact=True)
    manifest['models'][str(cut)]=meta
    return model,meta


def assert_targets(con,d,cut):
    if d.pkg_no.duplicated().any() or not (d.issue_time>=pd.Timestamp(cut)).all():raise ValueError('Invalid target clock/IDs')
    con.register('g5_targets',d[['pkg_no']])
    try:
        n=con.execute('SELECT count(*) FROM train JOIN g5_targets USING(pkg_no) WHERE '+fit_where(cut)).fetchone()[0]
        if n:raise ValueError('Fit/target ID overlap')
    finally:con.unregister('g5_targets')


def run(fold, run_id, smoke=False, config_path=None):
    exp=load_config();guard_fold(fold,exp)  # before config/cache/output IO
    cfg=json.loads(Path(config_path or ROOT/'config/research5.json').read_text());validate_config(cfg)
    if fold not in cfg['allowed_folds']:raise PermissionError('Fold not allowed')
    if not run_id or Path(run_id).name!=run_id or run_id in ['.','..']:raise ValueError('Unsafe run ID')
    out=ROOT/'runs'/run_id;out.mkdir(parents=True,exist_ok=False)
    manifest=dict(fold=fold,run_id=run_id,smoke=smoke,status='running',started=time.time(),config=cfg,models={},f3='sealed')
    def persist():dump(out/'manifest.json',manifest)
    def log(s):
        line=time.strftime('%H:%M:%S')+' '+s;print(line,flush=True)
        with (out/'run.log').open('a') as fp:fp.write(line+'\n')
    persist();con=None
    try:
        manifest['git']=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
        paths=list((ROOT/'f4').glob('*.py'))+list((ROOT/'tests').glob('*.py'))+list((ROOT/'config').glob('*.json'))+list((ROOT/'scripts').glob('*research5*'))+[ROOT/'docs/05_实验协议.md',ROOT/'docs/01_实验切分与信息边界.md',ROOT/'requirements.lock.txt',OFFICIAL]
        manifest['fingerprints']={}
        for p in paths:
            rel=p.relative_to(ROOT);dest=out/'snapshot'/rel;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dest);manifest['fingerprints'][str(rel)]=sha256_file(p)
        oldpaths=json.loads((ROOT/'reports/research5/prior_hashes.json').read_text())
        for p,h in oldpaths.items():
            if sha256_file(ROOT/p)!=h:raise ValueError('Protected prior file changed '+p)
        manifest['prior_hashes_sha256']=sha256_file(ROOT/'reports/research5/prior_hashes.json')
        base=ROOT/'runs'/cfg['base_runs'][fold];g4=ROOT/'runs'/cfg['research4_runs'][fold]
        bm=json.loads((base/'manifest.json').read_text());gm=json.loads((g4/'manifest.json').read_text())
        for m in [bm,gm]:assert m['status']=='success' and m['fold']==fold and not m['smoke']
        f=exp['folds'][fold];s=schedule(f['C'],cfg);manifest['times']=f;manifest['schedule']={k:str(v) for k,v in s.items()}
        log('Verify sources and reuse legal B0 models');con=open_cache(ROOT/'cache/data.duckdb',verify_sources=True)
        con.execute('SET threads='+str(cfg['num_threads']));con.execute("SET memory_limit='6GB'")
        np.random.seed(cfg['seed']);manifest['source_metadata']=json.loads(con.execute('SELECT document FROM metadata').fetchone()[0])
        sources=[dict(cutoff=f['I'],membership=bm['memberships']['inner_fit'],path=base/'B0_I.json'),dict(cutoff=f['B'],membership=bm['memberships']['base_fit'],path=base/'B0_B.json')]
        for tag in ['B0_A','B0_D','B0_R1']:
            meta=gm['models'][tag];sources.append(dict(cutoff=meta['cutoff'],membership=meta['fit_membership'],path=g4/Path(meta['models'][0]).name))
        vwhere=predicates(f)['outer'];hwhere=block_where(s['start'],s['end'])
        manifest['memberships']={'V':summarize(con,vwhere),'H':summarize(con,hwhere),'H_known':summarize(con,hwhere+f" AND sign_time < TIMESTAMP '{f['C']}'")}
        assert manifest['memberships']['V']['count']==EXPECTED[fold]['outer']
        assert manifest['memberships']['V']['id_sha256']==gm['memberships']['outer']['id_sha256']
        sample=f"pkg_no IN (SELECT pkg_no FROM train QUALIFY row_number() OVER(PARTITION BY CAST(issue_time AS DATE),lgs_company_nm ORDER BY pkg_no)<={cfg['smoke_per_day_provider']})" if smoke else 'TRUE'
        def sampled(where):return '('+where+') AND '+sample
        v=load_inputs(con,sampled(vwhere));h=load_inputs(con,sampled(hwhere))
        olddata=json.loads((base/'B0_calibration_14.json').read_text());old=OffsetRule(olddata['offsets'],olddata['fallback'],cfg['epsilon'])
        old.save(out/'old_rule.json')
        target={};target_meta={}
        # Reuse V raw files at B/C; M may require only a prediction, never a redundant fit.
        for stage,cut in [('B',pd.Timestamp(f['B'])),('M',s['middle']),('C',pd.Timestamp(f['C']))]:
            model,meta=model_for_cut(con,cut,cfg,sources,out,manifest)
            if model is None:raise ValueError('Insufficient target-model support')
            assert_targets(con,v,cut)
            if stage in ['B','C']:
                path=base/'B0_V_raw.csv.gz' if stage=='B' else g4/'B0_R1_raw_V.csv.gz'
                target[stage]=read_prediction(path,v)
                np.testing.assert_array_equal(target[stage],model.predict(v.lgs_company_nm,v.elapsed_hours))
            else:target[stage]=model.predict(v.lgs_company_nm,v.elapsed_hours)
            target_meta[stage]=meta
        fixed_model,fixed_meta=model_for_cut(con,s['start'],cfg,sources,out,manifest)
        fresh=np.full(len(h),np.nan);fixed=np.full(len(h),np.nan);cuts=np.full(len(h),np.datetime64('NaT'),dtype='datetime64[ns]');blocks=[]
        for cut,end in s['blocks']:
            mask=(h.issue_time>=cut)&(h.issue_time<end);d=h.loc[mask]
            model,meta=model_for_cut(con,cut,cfg,sources,out,manifest)
            blocks.append(dict(start=str(cut),end=str(end),model=meta,candidates=len(d)))
            if model is None or fixed_model is None:continue
            assert_targets(con,d,cut);assert_targets(con,d,s['start'])
            fresh[mask]=model.predict(d.lgs_company_nm,d.elapsed_hours);fixed[mask]=fixed_model.predict(d.lgs_company_nm,d.elapsed_hours);cuts[mask]=cut.to_datetime64()
        supported=np.isfinite(fresh)&np.isfinite(fixed);hs=h.loc[supported].reset_index(drop=True);fresh=fresh[supported];fixed=fixed[supported];cuts=cuts[supported]
        manifest['history_blocks']=blocks;manifest['H_supported']=dict(count=len(hs),id_sha256=id_hash(hs.pkg_no))
        save_predictions(out/'H_fresh_raw.csv.gz',hs,fresh);save_predictions(out/'H_fixed_raw.csv.gz',hs,fixed)
        manifest['H_predictions_saved_before_labels']=True;persist()
        labels=load_labels(con,sampled(hwhere)+f" AND sign_time < TIMESTAMP '{f['C']}'")
        labels=labels[labels.pkg_no.isin(hs.pkg_no)].reset_index(drop=True)
        ix=pd.Index(hs.pkg_no).get_indexer(labels.pkg_no);hk=hs.iloc[ix].reset_index(drop=True)
        kd=hk[['pkg_no','issue_time','lgs_company_nm']].merge(labels,on='pkg_no',validate='one_to_one')
        validate_oos(kd,cuts[ix],f['C'],set())  # actual fit-ID SQL exclusion was checked per prediction block
        y=kd.y_total_hours.to_numpy();rules={};calmeta={}
        for name,raw in [('fresh',fresh),('fixed',fixed)]:
            if len(kd)<cfg['min_calibration_count']:
                rule=old;meta=dict(status='insufficient_support',fallback='old',n=len(kd))
            else:
                cal=JointCalibrator(cfg['calibration'],cfg['epsilon']).fit(hk.lgs_company_nm,y,raw[ix],hk.elapsed_hours)
                rule=OffsetRule(cal.offsets,cal.fallback,cfg['epsilon']);meta=dict(status='fitted',n=len(kd),diagnostics=cal.diagnostics)
            rule.save(out/(name+'_rule.json'));restored=OffsetRule.load(out/(name+'_rule.json'))
            np.testing.assert_array_equal(rule.predict(hs.lgs_company_nm,raw,hs.elapsed_hours),restored.predict(hs.lgs_company_nm,raw,hs.elapsed_hours))
            rules[name]=restored;calmeta[name]=meta
        tail=tail_rule(kd,y,old.predict(hk.lgs_company_nm,fresh[ix],hk.elapsed_hours),cfg['tail'])
        dump(out/'tail_rule.json',tail);dump(out/'calibration_diagnostics.json',calmeta)
        manifest['calibration']=dict(cutoff=f['C'],known_n=len(kd),known_id_sha256=id_hash(kd.pkg_no),candidate_n=len(hs),tail=tail)
        coverage=[]
        for label,frame in [('H',h),('H_supported',hs),('Q14',load_inputs(con,sampled(predicates(f)['calibration_candidates'])+f" AND issue_time < TIMESTAMP '{pd.Timestamp(f['C'])-pd.Timedelta(days=14)}'"))]:
            known=set(kd.pkg_no) if label.startswith('H') else set(load_labels(con,sampled(predicates(f)['calibration_14'])).pkg_no)
            for g,d in frame.groupby('lgs_company_nm'):
                n=int(d.pkg_no.isin(known).sum());coverage.append(dict(source=label,provider=g,candidates=len(d),known=n,fraction=n/len(d),date_min=str(d.issue_time.min()),date_max=str(d.issue_time.max())))
        dump(out/'coverage.json',coverage)
        # Composition uses only current decision-time attributes, never future labels.
        composition=[]
        for label,frame in [('H',h),('H_known',hk),('V',v)]:
            for dim in ['lgs_company_nm','shpp_prvn_nm','shpp_chnl','mode_category']:
                d=frame if dim=='lgs_company_nm' else frame[frame.lgs_company_nm==cfg['tail']['provider']]
                for value,n in d[dim].fillna('__MISSING__').value_counts().items():composition.append(dict(source=label,dimension=dim,value=value,n=int(n),share=float(n/len(d))))
        dump(out/'composition.json',composition)
        preds={};strategy_meta={}
        for name in cfg['strategies']:
            stage,method,*extra=name.split('_');rule=OffsetRule({},0,cfg['epsilon']) if method=='raw' else old if method=='old' else rules[method]
            offsets=rule.offsets.copy()
            if extra:offsets[cfg['tail']['provider']]=offsets.get(cfg['tail']['provider'],rule.fallback)+tail['amount']
            applied=OffsetRule(offsets,rule.fallback,cfg['epsilon']);applied.save(out/(name+'_rule.json'))
            t=OffsetRule.load(out/(name+'_rule.json')).predict(v.lgs_company_nm,target[stage],v.elapsed_hours)
            if name in cfg['references'] and not smoke:
                path=(base/('B0_V_'+('raw' if method=='raw' else '14')+'.csv.gz')) if stage=='B' else (g4/('B0_R1_'+('raw' if method=='raw' else 'old')+'_V.csv.gz'))
                np.testing.assert_array_equal(t,read_prediction(path,v))
            save_predictions(out/(name+'_V.csv.gz'),v,t);preds[name]=t
            strategy_meta[name]=dict(model_cutoff=target_meta[stage]['cutoff'],calibration_cutoff=None if method=='raw' else f['C'],
                calibration_source='none' if method=='raw' else 'Q14' if method=='old' else 'H_'+method,
                tail=bool(extra),reference=name in cfg['references'],offsets=offsets,fallback=rule.fallback)
        manifest['strategies']=strategy_meta;manifest['predictions_saved_before_scoring']=True;persist();log('All registered predictions saved; scoring complete V')
        vl=load_labels(con,sampled(vwhere),v.pkg_no);results={};checks={}
        for name,t in preds.items():
            r=score_frame(v,vl,t,strategy_meta[name]['offsets']);z=vl.y_total_hours.to_numpy()-t
            for g,stats in r['groups'].items():
                m=v.lgs_company_nm.to_numpy()==g;stats.update(residual_q90=empirical_quantile(z[m],.9),residual_q97=empirical_quantile(z[m],.97),pen_ontime=500*max(.9-stats['ontime_rate'],0),pen_severe=500*max(stats['severe_rate']-.03,0))
            loaded=pd.read_csv(out/(name+'_V.csv.gz'),dtype={'pkg_no':str},float_precision='round_trip');validate_predictions(v.pkg_no.tolist(),loaded.to_dict('records'))
            saved=loaded.set_index('pkg_no').loc[v.pkg_no].pred_hours.to_numpy();np.testing.assert_array_equal(t,saved)
            other=official_metrics(v.lgs_company_nm,vl.y_total_hours,saved)
            checks[name]=max(abs(r[k]-other[k]) for k in ['A','B','ME','pen_ontime','pen_severe','pred_mean','true_mean','MAE']);assert checks[name]<1e-8
            results[name]=r
        dump(out/'results.json',results);dump(out/'score_recheck.json',checks)
        manifest.update(status='success',elapsed_seconds=time.time()-manifest['started'])
        manifest['artifacts']={p.name:sha256_file(p) for p in out.iterdir() if p.is_file() and p.name not in ['manifest.json','run.log']};persist();log('SUCCESS '+run_id)
    except BaseException as exc:
        manifest.update(status='failed',error=str(exc),traceback=traceback.format_exc());persist();log('FAILED '+str(exc));raise
    finally:
        if con is not None:con.close()


def main():
    p=argparse.ArgumentParser();p.add_argument('--fold',required=True);p.add_argument('--run-id',required=True);p.add_argument('--smoke',action='store_true');p.add_argument('--config');a=p.parse_args();run(a.fold,a.run_id,a.smoke,a.config)
if __name__=='__main__':main()
