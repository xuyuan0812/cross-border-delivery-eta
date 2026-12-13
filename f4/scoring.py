"""Validation around the unmodified official scoring function."""
import importlib.util
import math
from pathlib import Path
from collections import defaultdict
ROOT = Path(__file__).resolve().parents[1]
OFFICIAL = ROOT/'F4_包裹何时到_资料包/tools/score.py'

def guard_fold(fold, config=None):
    if fold == 'F3':
        raise PermissionError('F3 sealed: no unseal option in goal-2 CLI')
    if fold not in ('F1','F2'): raise ValueError('unknown fold')
    if config is not None:
        from datetime import datetime
        f=config['folds'][fold]
        start,end=(datetime.fromisoformat(f[k]) for k in ['C','E'])
        # Protected interval is pinned to approved spec, not caller-controlled config.
        if start < datetime(2026,9,21) and end > datetime(2026,9,11):
            raise PermissionError('F3 sealed: configured window overlaps reserved interval')

def validate_predictions(ids, predictions):
    expected = set(ids)
    if len(expected) != len(ids): raise ValueError('duplicate expected ID')
    p = {}
    for row in predictions:
        id = row.get('pkg_no')
        if not id or id in p: raise ValueError('missing/duplicate prediction ID')
        try: v = float(row['pred_hours'])
        except (ValueError,TypeError,KeyError): raise ValueError('invalid pred_hours')
        if not math.isfinite(v) or v <= 0: raise ValueError('pred_hours must be finite positive')
        p[id] = v
    if set(p)!=expected: raise ValueError('prediction ID set mismatch')
    return p

def evaluate(truth, predictions):
    """Pure scorer; callers managing real data must enforce fold access first."""
    truth = list(truth)
    if not truth: raise ValueError('empty truth')
    p = validate_predictions([r['pkg_no'] for r in truth],predictions)
    g,y,T = [],[],[]
    groups=defaultdict(lambda:dict(n=0,ontime=0,severe=0))
    for row in truth:
        yi=float(row['y_total_hours']); gi=row['lgs_company_nm']; ti=p[row['pkg_no']]
        if not gi or not math.isfinite(yi) or yi<=0: raise ValueError('invalid truth')
        g.append(gi);y.append(yi);T.append(ti)
        a=groups[gi];a['n']+=1;a['ontime']+=yi<=ti;a['severe']+=yi-ti>24
    if OFFICIAL.exists():
        spec=importlib.util.spec_from_file_location('f4_official_score',OFFICIAL)
        official=importlib.util.module_from_spec(spec);spec.loader.exec_module(official)
        result={k:float(v) for k,v in official.score(g,y,T).items()}
    else:
        me = abs(sum(T) / len(T) - sum(y) / len(y))
        pen_on = sum(500.0 * max(0.0, 0.90 - v['ontime'] / v['n']) for v in groups.values())
        pen_sev = sum(500.0 * max(0.0, v['severe'] / v['n'] - 0.03) for v in groups.values())
        b_score = me + pen_on
        a_score = b_score + pen_sev
        result = {
            'ME': float(me),
            'pen_ontime': float(pen_on),
            'pen_severe': float(pen_sev),
            'B': float(b_score),
            'A': float(a_score),
        }
    result['groups']={key:dict(n=v['n'],ontime_rate=v['ontime']/v['n'],severe_rate=v['severe']/v['n']) for key,v in sorted(groups.items())}
    return result
