"""Single registered F3 acceptance. Development guards remain untouched."""
import argparse
import json
import shutil
import subprocess
import time
import traceback
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
from .data import open_cache, dump, sha256_file
from .splits import load_config, summarize, predicates, EXPECTED
from .scoring import guard_fold, OFFICIAL, validate_predictions
from .baselines import load_inputs, load_labels, save_predictions, score_frame, id_hash
from .calibration import JointCalibrator
from .models import FixedQuantiles
from .research5 import OffsetRule, tail_rule, schedule, model_for_cut, assert_targets, validate_oos, block_where, fit_where

ROOT=Path(__file__).resolve().parents[1]
STRATEGIES=['C_old','C_old_tail']
TIMES={'I':'2026-08-18 00:00:00','J':'2026-08-21 00:00:00','B':'2026-08-26 00:00:00','K':'2026-09-04 00:00:00','C':'2026-09-11 00:00:00','E':'2026-09-21 00:00:00'}

def now():return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()

def validate_registration(reg):
    if reg['fold']!='F3' or reg['strategies']!=STRATEGIES or reg['expected_times']!=TIMES or reg['expected_outer_n']!=989596 or reg['tail_target']!=.03:
        raise ValueError('Only the two registered F3 strategies, dates and gates are allowed')
    if reg['candidate_freeze']!='reports/research5/candidate_freeze.json' or reg['protocol']!='docs/06_F3独立验收协议.md':
        raise ValueError('Unregistered source/protocol')

def verify_hashes(root, hashes):
    for name,expected in hashes.items():
        if sha256_file(Path(root)/name)!=expected:raise ValueError('Fingerprint drift: '+name)

def original(root):
    reg=json.loads((root/'config/research6.json').read_text());validate_registration(reg)
    frozen=json.loads((root/reg['candidate_freeze']).read_text())
    committed=subprocess.check_output(['git','show',reg['frozen_commit']+':'+reg['candidate_freeze']],cwd=root)
    if committed!=(root/reg['candidate_freeze']).read_bytes():raise ValueError('Candidate differs from c328f1d')
    verify_hashes(root,frozen['code_sha256'])
    if frozen['selected']!='C_old_tail':raise ValueError('Wrong frozen candidate')
    if load_config(root/'config/experiment.json')['folds']['F3']!=TIMES:raise ValueError('Frozen F3 times changed')
    return reg,frozen

def locked_paths(root):
    return sorted([*root.glob('f4/*.py'),*root.glob('tests/*.py'),*root.glob('config/*.json'),
        root/'docs/06_F3独立验收协议.md',root/'docs/01_实验切分与信息边界.md',
        root/'reports/research5/candidate_freeze.json',root/'requirements.lock.txt',root/'scripts/verify_acceptance6.py',
        root/'F4_包裹何时到_资料包/tools/score.py'])

def authorize(root):
    path=root/'reports/research6/acceptance_lock.json'
    if not path.exists():raise PermissionError('F3 acceptance is not registered and sealed')
    lock=json.loads(path.read_text());reg,frozen=original(root)
    if lock['strategies']!=STRATEGIES or lock['status']!='sealed':raise PermissionError('Invalid lock')
    verify_hashes(root,lock['fingerprints']);verify_hashes(root,lock['evidence'])
    current={str(p.relative_to(root)) for p in locked_paths(root)}
    if current!=set(lock['fingerprints']):raise ValueError('Implementation inventory changed')
    return reg,frozen,lock

def claim_run(path,run_id,lock_hash):
    import fcntl
    with path.with_suffix(path.suffix+".claim.lock").open("a+") as mutex:
        fcntl.flock(mutex.fileno(),fcntl.LOCK_EX)
        try:return _claim_run_unlocked(path,run_id,lock_hash)
        finally:fcntl.flock(mutex.fileno(),fcntl.LOCK_UN)

def _claim_run_unlocked(path,run_id,lock_hash):
    previous=None
    if path.exists():
        previous=json.loads(path.read_text())
        if previous['status']!='failed' or previous['exposed'] or previous['lock_hash']!=lock_hash:
            raise PermissionError('Acceptance already active/exposed; only rescore frozen files')
        # Retain the failed attempt, never erase its audit state.
        archive=path.with_name(path.stem+'.'+previous.get('run_id','previous')+'.json')
        if not archive.exists():archive.write_bytes(path.read_bytes())
    state=dict(run_id=run_id,lock_hash=lock_hash,status='running',exposed=False,opened_at=now())
    if previous is None:
        with path.open('x') as fp:json.dump(state,fp,indent=2)
    else:dump(path,state)
    return state

def seal(root=ROOT):
    root=Path(root);reg,frozen=original(root);report=root/'reports/research6'
    tests=json.loads((report/'test_gate.json').read_text());dev=json.loads((report/'dev_replay_gate.json').read_text())
    if tests['status']!='passed' or dev['status']!='passed':raise PermissionError('Tests and opened-development replay must pass first')
    verify_hashes(root,tests['fingerprints']);verify_hashes(root,dev['fingerprints'])
    audit=json.loads((report/'prior_F3_use_audit.json').read_text())
    if audit['suspect_runs'] or audit['F3_tabular_files']:raise PermissionError('Prior F3 use requires explicit revised independence record')
    evidence=[report/'test_gate.json',report/'tests.txt',report/'dev_replay_gate.json',report/'prior_F3_use_audit.json',report/'freeze_preflight.json',report/'prior_hashes.json']
    lock=dict(status='sealed',sealed_at=now(),strategies=STRATEGIES,git_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip(),
        fingerprints={str(p.relative_to(root)):sha256_file(p) for p in locked_paths(root)},evidence={str(p.relative_to(root)):sha256_file(p) for p in evidence})
    with (report/'acceptance_lock.json').open('x') as fp:json.dump(lock,fp,ensure_ascii=False,indent=2)
    return lock

def fit_b0(con,cut,cfg,sources,out,manifest):
    return model_for_cut(con,cut,cfg,sources,out,manifest)

def pair_predictions(d,raw,old,tail):
    offsets=old.offsets.copy();g=tail['provider'];offsets[g]=offsets.get(g,old.fallback)+tail['amount']
    candidate=OffsetRule(offsets,old.fallback,old.epsilon)
    ref=old.predict(d.lgs_company_nm,raw,d.elapsed_hours);cand=candidate.predict(d.lgs_company_nm,raw,d.elapsed_hours)
    other=d.lgs_company_nm.to_numpy()!=g
    np.testing.assert_array_equal(ref[other],cand[other])
    if (cand<ref).any():raise AssertionError('Positive tail correction shortened promise')
    return ref,cand

def reported_offsets(groups,rule):
    return {str(g):rule.offsets.get(str(g),rule.fallback) for g in groups}

def verdict(ref,candidate,gates,tail_target):
    ds={g:dict(delta_ontime=candidate['groups'][g]['ontime_rate']-v['ontime_rate'],delta_severe=candidate['groups'][g]['severe_rate']-v['severe_rate']) for g,v in ref['groups'].items()}
    da=candidate['A']-ref['A']
    stable=bool(da<=gates['max_A_increase'] and all(v['delta_severe']<=gates['max_severe_increase']+1e-12 and -v['delta_ontime']<=gates['max_ontime_decrease']+1e-12 for v in ds.values()))
    return dict(classification='failed' if not stable else 'overall_better' if da<0 else 'acceptable_not_better',stability_passed=stable,delta_A=da,
        tail_target_passed=bool(candidate['groups']['LSP_0004']['severe_rate']<=tail_target),provider_changes=ds,
        recommended='C_old_tail' if stable and da<0 else 'C_old',gates=gates,tail_target=tail_target)

def _pipeline(root,fold,run_id):
    root=Path(root);f3=fold=='F3';state=None;statepath=root/'reports/research6/execution_state.json'
    if f3:
        reg,frozen,lock=authorize(root)
    else:
        guard_fold(fold,load_config(root/'config/experiment.json'));reg,frozen=original(root);lock=None
    if Path(run_id).name!=run_id or run_id in ['','.','..']:raise ValueError('Unsafe run ID')
    out=root/'runs'/run_id
    if out.exists():raise FileExistsError(out)
    if f3:state=claim_run(statepath,run_id,sha256_file(root/'reports/research6/acceptance_lock.json'))
    out.mkdir(parents=True,exist_ok=False);started=time.perf_counter();cfg=frozen['config'];exp=load_config(root/'config/experiment.json');f=exp['folds'][fold]
    manifest=dict(run_id=run_id,fold=fold,status='running',started_at=now(),exposed=False,strategies=STRATEGIES,times=f,models={},config=cfg,
        dedicated_acceptance=f3,lock_sha256=state['lock_hash'] if state else None)
    def persist():dump(out/'manifest.json',manifest)
    def log(msg):
        line=now()+' '+msg;print(line,flush=True)
        with (out/'run.log').open('a') as fp:fp.write(line+'\n')
    persist();con=None
    try:
        manifest['fingerprints']={}
        for path in locked_paths(root):
            rel=path.relative_to(root);dest=out/'snapshot'/rel;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,dest);manifest['fingerprints'][str(rel)]=sha256_file(path)
        if f3:shutil.copy2(root/'reports/research6/acceptance_lock.json',out/'acceptance_lock.json')
        verify_hashes(root,json.loads((root/'reports/research6/prior_hashes.json').read_text()))
        log('Verify original data SHA256; fit only legal historical labels')
        con=open_cache(root/'cache/data.duckdb',verify_sources=True);con.execute('SET threads='+str(cfg['num_threads']));con.execute("SET memory_limit='6GB'")
        manifest['source_metadata']=json.loads(con.execute('SELECT document FROM metadata').fetchone()[0]);np.random.seed(cfg['seed'])
        s=schedule(f['C'],cfg);qwhere=block_where(pd.Timestamp(f['B']),pd.Timestamp(f['C'])-pd.Timedelta(days=14));hwhere=block_where(s['start'],s['end']);vwhere=predicates(f)['outer']
        manifest['memberships']={k:summarize(con,w) for k,w in [('V',vwhere),('Q14',qwhere),('H',hwhere)]}
        assert manifest['memberships']['V']['count']==EXPECTED[fold]['outer']
        original_members=json.loads((root/'reports/split_manifest.json').read_text())['folds'][fold]['sets']['outer']
        assert manifest['memberships']['V']['id_sha256']==original_members['id_sha256']
        v=load_inputs(con,vwhere);q=load_inputs(con,qwhere);h=load_inputs(con,hwhere)
        # F1 replay recovers identical legal models from goal 5; F3 does not reuse any R3/offline model.
        sources=[]
        if not f3:
            prior=root/'runs'/frozen['selected_runs'][fold];pm=json.loads((prior/'manifest.json').read_text())
            for cut,meta in pm['models'].items():sources.append(dict(cutoff=cut,membership=meta['membership'],path=prior/meta['model']))
        model_b,mb=fit_b0(con,f['B'],cfg,sources,out,manifest)
        model_c,mc=fit_b0(con,f['C'],cfg,sources,out,manifest)
        if model_b is None or model_c is None:raise ValueError('Insufficient B/C fit support')
        assert_targets(con,q,f['B']);assert_targets(con,v,f['C'])
        qb=model_b.predict(q.lgs_company_nm,q.elapsed_hours);vc=model_c.predict(v.lgs_company_nm,v.elapsed_hours)
        save_predictions(out/'Q14_raw.csv.gz',q,qb);save_predictions(out/'V_C_raw.csv.gz',v,vc)
        hraw=np.full(len(h),np.nan);hc=np.full(len(h),np.datetime64('NaT'),dtype='datetime64[ns]');blocks=[];first_ok=True
        for index,(cut,end) in enumerate(s['blocks']):
            model,meta=fit_b0(con,cut,cfg,sources,out,manifest)
            if index==0:first_ok=model is not None
            mask=(h.issue_time>=cut)&(h.issue_time<end);block=h.loc[mask]
            blocks.append(dict(start=str(cut),end=str(end),fit=meta,candidates=len(block)))
            if model is None or not first_ok:continue
            assert_targets(con,block,cut);hraw[mask]=model.predict(block.lgs_company_nm,block.elapsed_hours);hc[mask]=cut.to_datetime64()
        ok=np.isfinite(hraw);hs=h.loc[ok].reset_index(drop=True);hraw=hraw[ok];hc=hc[ok]
        save_predictions(out/'H_fresh_raw.csv.gz',hs,hraw);manifest['history_blocks']=blocks
        manifest['H_supported']=dict(n=len(hs),id_sha256=id_hash(hs.pkg_no));manifest['calibration_predictions_saved_at']=now();persist()
        # Read only Q14/H labels known at C, after saving corresponding OOS predictions.
        known_clause=f" AND sign_time < TIMESTAMP '{f['C']}'"
        ql=load_labels(con,qwhere+known_clause)
        if not len(ql):raise ValueError('No known Q14 labels; frozen old calibration cannot be fitted')
        qi=pd.Index(q.pkg_no).get_indexer(ql.pkg_no);qk=q.iloc[qi].reset_index(drop=True)
        validate_oos(qk[['pkg_no','issue_time']].merge(ql,on='pkg_no'),[f['B']]*len(ql),f['C'],set())
        cal=JointCalibrator(cfg['calibration'],cfg['epsilon']).fit(qk.lgs_company_nm,ql.y_total_hours,qb[qi],qk.elapsed_hours)
        old=OffsetRule(cal.offsets,cal.fallback,cfg['epsilon']);old.save(out/'old_rule.json');dump(out/'old_calibration.json',cal.diagnostics)
        restored=OffsetRule.load(out/'old_rule.json');np.testing.assert_array_equal(old.predict(q.lgs_company_nm,qb,q.elapsed_hours),restored.predict(q.lgs_company_nm,qb,q.elapsed_hours))
        hl=load_labels(con,hwhere+known_clause);hl=hl[hl.pkg_no.isin(hs.pkg_no)].reset_index(drop=True)
        hi=pd.Index(hs.pkg_no).get_indexer(hl.pkg_no);hk=hs.iloc[hi].reset_index(drop=True)
        hd=hk[['pkg_no','issue_time','lgs_company_nm']].merge(hl,on='pkg_no',validate='one_to_one');validate_oos(hd,hc[hi],f['C'],set())
        tail=tail_rule(hd,hl.y_total_hours,old.predict(hk.lgs_company_nm,hraw[hi],hk.elapsed_hours),cfg['tail']);dump(out/'tail_rule.json',tail)
        preds=dict(zip(STRATEGIES,pair_predictions(v,vc,old,tail)));coverage=[]
        for label,frame,known in [('Q14',q,ql),('H',h,hl),('H_supported',hs,hl)]:
            for group,d in frame.groupby('lgs_company_nm'):
                n=int(d.pkg_no.isin(known.pkg_no).sum());coverage.append(dict(source=label,provider=group,candidates=len(d),known=n,fraction=n/len(d),date_min=str(d.issue_time.min()),date_max=str(d.issue_time.max())))
        dump(out/'coverage.json',coverage)
        manifest['calibration']=dict(cutoff=f['C'],Q14_known_n=len(ql),Q14_known_id_sha256=id_hash(ql.pkg_no),H_known_n=len(hl),H_known_id_sha256=id_hash(hl.pkg_no),tail=tail)
        receipt=dict(saved_at=now(),fold=fold,run_id=run_id,member_id_sha256=id_hash(v.pkg_no),n=len(v),lock_sha256=manifest['lock_sha256'],predictions={})
        for name,t in preds.items():
            path=out/(name+'_V.csv.gz');save_predictions(path,v,t)
            saved=pd.read_csv(path,dtype={'pkg_no':str},float_precision='round_trip');validate_predictions(v.pkg_no.tolist(),saved.to_dict('records'))
            np.testing.assert_array_equal(saved.pred_hours.to_numpy(),t)
            receipt['predictions'][name]=dict(file=path.name,sha256=sha256_file(path))
        dump(out/'prediction_receipt.json',receipt);manifest['prediction_receipt_sha256']=sha256_file(out/'prediction_receipt.json');manifest['predictions_saved_before_scoring']=True;persist()
        for name,rec in receipt['predictions'].items():assert sha256_file(out/rec['file'])==rec['sha256']
        if f3:
            state.update(exposed=True,score_started_at=now());dump(statepath,state)
        manifest.update(exposed=True,score_started_at=now());persist();log('Both complete predictions hashed; reveal complete outer truth now')
        truth=load_labels(con,vwhere,v.pkg_no);results={}
        for name,t in preds.items():
            offsets=reported_offsets(v.lgs_company_nm.unique(),old)
            if name=='C_old_tail':offsets[tail['provider']]=offsets.get(tail['provider'],old.fallback)+tail['amount']
            results[name]=score_frame(v,truth,t,offsets)
        dump(out/'results.json',results);conclusion=verdict(results['C_old'],results['C_old_tail'],cfg['gates'],reg['tail_target']);dump(out/'verdict.json',conclusion)
        other=v.lgs_company_nm.to_numpy()!=tail['provider'];delta=preds['C_old_tail']-preds['C_old']
        comparison=dict(other_providers_exact=bool(np.array_equal(preds['C_old'][other],preds['C_old_tail'][other])),tail_amount=tail['amount'],at_cap=bool(tail['amount']==cfg['tail']['clip_hours']),
            tail_actual_min=float(delta[~other].min()),tail_actual_max=float(delta[~other].max()),tail_actual_mean=float(delta[~other].mean()),
            delta_metrics={k:results['C_old_tail'][k]-results['C_old'][k] for k in ['A','B','ME','pen_ontime','pen_severe','pred_mean','MAE']})
        dump(out/'pair_comparison.json',comparison)
        if not f3:
            checks={}
            for name in STRATEGIES:
                oldp=pd.read_csv(prior/(name+'_V.csv.gz'),dtype={'pkg_no':str},float_precision='round_trip').set_index('pkg_no').loc[v.pkg_no].pred_hours.to_numpy()
                error=float(np.max(np.abs(oldp-preds[name])));checks[name]=error
                if error>1e-8:raise ValueError('Opened development replay differs from frozen predictions: '+str(checks))
            dump(out/'development_equivalence.json',dict(status='passed',max_prediction_errors=checks))
        manifest.update(status='success',finished_at=now(),elapsed_seconds=time.perf_counter()-started)
        manifest['artifacts']={p.name:sha256_file(p) for p in out.iterdir() if p.is_file() and p.name not in ['manifest.json','run.log']};persist()
        if state is not None:state.update(status='success',finished_at=now(),prediction_receipt_sha256=manifest['prediction_receipt_sha256']);dump(statepath,state)
        log('SUCCESS '+run_id)
        return manifest
    except BaseException as exc:
        manifest.update(status='failed',error=str(exc),traceback=traceback.format_exc(),finished_at=now());persist()
        if state is not None:state.update(status='failed',error=str(exc),finished_at=now());dump(statepath,state)
        log('FAILED '+str(exc));raise
    finally:
        if con is not None:con.close()

def run_acceptance(run_id,root=ROOT):return _pipeline(Path(root),'F3',run_id)

def dev_replay(fold,run_id,root=ROOT):
    guard_fold(fold,load_config(Path(root)/'config/experiment.json'))
    m=_pipeline(Path(root),fold,run_id)
    gate=dict(status='passed',fold=fold,run_id=run_id,finished_at=now(),fingerprints=m['fingerprints'])
    dump(Path(root)/'reports/research6/dev_replay_gate.json',gate)
    return m

def main():
    p=argparse.ArgumentParser();sp=p.add_subparsers(dest='command',required=True)
    d=sp.add_parser('dev-replay');d.add_argument('--fold',choices=['F1','F2'],required=True);d.add_argument('--run-id',required=True)
    sp.add_parser('seal');r=sp.add_parser('execute');r.add_argument('--run-id',required=True)
    a=p.parse_args()
    if a.command=='dev-replay':dev_replay(a.fold,a.run_id)
    elif a.command=='seal':print(json.dumps(seal(),ensure_ascii=False,indent=2))
    else:run_acceptance(a.run_id)
if __name__=='__main__':main()
