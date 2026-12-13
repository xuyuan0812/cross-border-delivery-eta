"""Configured time membership; all predicates preserve late outer truths."""
import json,hashlib
from pathlib import Path
from datetime import datetime,timedelta
ROOT=Path(__file__).resolve().parents[1]

def load_config(path=None):
    c=json.loads(Path(path or ROOT/'config/experiment.json').read_text())
    for f in c['folds'].values():
        vals=[datetime.fromisoformat(f[k]) for k in ['I','J','B','K','C','E']]
        if vals!=sorted(vals) or len(set(vals))!=6: raise ValueError('invalid fold chronology')
    return c

def predicates(f):
    # Validate timestamps before embedding literals in SQL.
    d={k:datetime.fromisoformat(v) for k,v in f.items()}
    q=lambda k:"TIMESTAMP '"+d[k].isoformat(' ')+"'"
    window=lambda a,b:f'issue_time >= {q(a)} AND issue_time < {q(b)}'
    cal=window('B','K')
    p=dict(inner_fit=f'issue_time < {q("I")} AND sign_time < {q("I")}',
           inner_candidates=window('I','J'),
           inner_known=window('I','J')+f' AND sign_time < {q("B")}',
           base_fit=f'issue_time < {q("B")} AND sign_time < {q("B")}',
           calibration_candidates=cal,
           calibration_known=cal+f' AND sign_time < {q("C")}',
           outer=window('C','E'),
           pay_outer=f'pay_time >= {q("C")} AND pay_time < {q("E")}')
    for m in [14,21]:
        p[f'calibration_{m}']=p['calibration_known']+f" AND issue_time < TIMESTAMP '{(d['C']-timedelta(days=m)).isoformat(' ')}'"
    for k in ['I','B','C']:p['pool_'+k]=f'issue_time < {q(k)}'
    return p

def summarize(con,where):
    groups=dict(con.execute('SELECT lgs_company_nm,count(*) FROM train WHERE '+where+' GROUP BY 1 ORDER BY 1').fetchall())
    h=hashlib.sha256();n=0
    cur=con.execute('SELECT pkg_no FROM train WHERE '+where+' ORDER BY pkg_no')
    while True:
        rows=cur.fetchmany(50000)
        if not rows:break
        for (id,) in rows:h.update((id+'\n').encode());n+=1
    return dict(count=n,by_provider=groups,id_sha256=h.hexdigest(),predicate=where,
                fingerprint_definition='sha256(sorted UTF-8 pkg_no + newline)')

EXPECTED={
'F1':dict(inner_fit=92986,inner_candidates=356706,inner_known=140158,base_fit=885819,calibration_candidates=946334,calibration_known=825981,calibration_14=229976,calibration_21=0,outer=466926,pay_outer=493542),
'F2':dict(inner_fit=542406,inner_candidates=322774,inner_known=152376,base_fit=1463464,calibration_candidates=895653,calibration_known=817977,calibration_14=196763,calibration_21=0,outer=502935,pay_outer=497610),
'F3':dict(inner_fit=1072910,inner_candidates=294518,inner_known=141680,base_fit=2034911,calibration_candidates=805540,calibration_known=728259,calibration_14=188003,calibration_21=0,outer=989596,pay_outer=1005100)}

def build_manifest(con,config):
    result=dict(folds={},count_differences=[],f3_status='sealed; counts only')
    for name,f in config['folds'].items():
        p=predicates(f);sets={k:summarize(con,v) for k,v in p.items()}
        sets['issue_only']=summarize(con,f'({p["outer"]}) AND NOT ({p["pay_outer"]})')
        sets['pay_only']=summarize(con,f'({p["pay_outer"]}) AND NOT ({p["outer"]})')
        sets['calibration_21']['empty_expected_under_current_window']=True
        result['folds'][name]=dict(times=f,sets=sets,source_pools={'inner':'pool_I','calibration':'pool_B','outer':'pool_C'})
        for key,n in EXPECTED[name].items():
            if sets[key]['count']!=n:result['count_differences'].append(dict(fold=name,set=key,expected=n,actual=sets[key]['count']))
    result['final_history_pool']=summarize(con,'TRUE')
    result['final_history_pool']['source']='official train only; both final training and test history'
    return result
