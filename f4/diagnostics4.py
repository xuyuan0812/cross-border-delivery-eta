"""Read-only goal-4 diagnostics from frozen B0/B2 predictions.

No diagnostic output is an input to calibration. In particular, complete Q
truth is written only under ``diagnostic_future/`` after the known-at-C report.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .data import dump, fingerprint, sha256_file
from .scoring import guard_fold, validate_predictions
from .splits import ROOT, load_config, predicates


def _id_hash(ids):
    return hashlib.sha256(''.join(str(x) + '\n' for x in sorted(ids)).encode()).hexdigest()


def _stats(frame):
    n = len(frame)
    if not n:
        return dict(n_evaluated=0, residual_mean=None, residual_q90=None, residual_q97=None,
                    ontime_n=0, severe_n=0, ontime_rate=None, severe_rate=None)
    y = frame.y_total_hours.to_numpy(float)
    t = frame.pred_hours.to_numpy(float)
    z = y - t
    ontime = int((y <= t).sum())
    severe = int((z > 24).sum())
    return dict(n_evaluated=n, residual_mean=float(z.mean()),
                residual_q90=float(np.quantile(z, .90, method='inverted_cdf')),
                residual_q97=float(np.quantile(z, .97, method='inverted_cdf')),
                ontime_n=ontime, severe_n=severe, ontime_rate=ontime / n, severe_rate=severe / n)


def _write_table(out, name, rows):
    dump(out / (name + '.json'), rows)
    pd.DataFrame(rows).to_csv(out / (name + '.csv'), index=False)


def _groups(frame, column):
    # Dropna=False retains missing channel/mode/state rows in all denominators.
    for value, group in frame.groupby(column, dropna=False, sort=True):
        yield None if pd.isna(value) else str(value), group


def _q_summary(frame, model, strategy, future=False):
    rows = []
    for dimension, column in [('age_days', 'age_days'), ('provider', 'lgs_company_nm'),
                              ('issue_date', 'issue_date')]:
        for value, sub in _groups(frame, column):
            known = sub.known_at_C
            rows.append(dict(model=model, strategy=strategy, split='Q', dimension=dimension,
                             group=value, n_candidates=len(sub), n_known=int(known.sum()),
                             known_fraction=float(known.mean()),
                             label_scope='diagnostic_future' if future else 'known_at_C',
                             calibration_allowed=False,
                             **_stats(sub if future else sub.loc[known])))
    return rows


def _provider_summary(frame, other, model, strategy, split, future=False):
    frame = frame.loc[frame.lgs_company_nm.isin(['LSP_0004', '0004'])]
    other = other.loc[other.lgs_company_nm.isin(['LSP_0004', '0004'])]
    rows = []
    evaluated = frame if split == 'V' or future else frame.loc[frame.known_at_C]
    stats = _stats(evaluated)
    n, severe_n = stats['n_evaluated'], stats['severe_n']
    penalty = 500 * max(severe_n / n - .03, 0) if n else None
    for dimension, column in [('issue_date', 'issue_date'), ('channel', 'shpp_chnl'),
                              ('mode', 'mode_category'), ('state', 'shpp_prvn_nm')]:
        other_shares = {value: len(group) / len(other) for value, group in _groups(other, column)}
        for value, sub in _groups(frame, column):
            known = sub.known_at_C
            substats = _stats(sub if split == 'V' or future else sub.loc[known])
            share = len(sub) / len(frame)
            other_share = other_shares.get(value, 0.) if len(other) else None
            qshare, vshare = (share, other_share) if split == 'Q' else (other_share, share)
            rows.append(dict(
                model=model, strategy=strategy, split=split, provider='LSP_0004',
                dimension=dimension, group=value, n_candidates=len(sub),
                n_known=int(known.sum()), known_fraction=float(known.mean()),
                candidate_share=share, q_candidate_share=qshare, v_candidate_share=vshare,
                share_change_v_minus_q=vshare - qshare if qshare is not None and vshare is not None else None,
                label_scope=('outer_evaluation' if split == 'V' else
                             'diagnostic_future' if future else 'known_at_C'),
                calibration_allowed=False, **substats,
                provider_n_candidates=len(frame), provider_n_evaluated=n,
                provider_severe_n=severe_n, provider_severe_penalty=penalty,
                # Components sum to 500 * provider severe rate BEFORE the one
                # provider-level 15-point allowance, never subgroup clipping.
                severe_rate_penalty_component=500 * substats['severe_n'] / n if n else None,
                # A descriptive proportional allocation of the one official
                # provider penalty; this is not a score of the subgroup.
                severe_penalty_allocation=(penalty * substats['severe_n'] / severe_n
                                           if severe_n else 0. if n else None),
            ))
    return rows


def _load_members(con, where, cutoff, expected, split):
    columns = 'pkg_no,issue_time,elapsed_hours,lgs_company_nm,shpp_chnl,mode_category,shpp_prvn_nm'
    frame = con.execute('SELECT ' + columns + ' FROM train WHERE ' + where + ' ORDER BY pkg_no').fetchdf()
    if frame.pkg_no.duplicated().any() or frame.pkg_no.isna().any():
        raise ValueError(split + ' duplicate/missing source ID')
    if len(frame) != expected['count'] or _id_hash(frame.pkg_no) != expected['id_sha256']:
        raise ValueError(split + ' membership fingerprint mismatch')
    if not len(frame):
        raise ValueError(split + ' empty membership')
    frame['issue_date'] = frame.issue_time.dt.strftime('%Y-%m-%d')
    frame['age_days'] = np.floor((pd.Timestamp(cutoff) - frame.issue_time).dt.total_seconds() / 86400).astype(int)
    return frame


def _attach_labels(con, inputs, where, cutoff, known_only):
    condition = where + (' AND sign_time < ?::TIMESTAMP' if known_only else '')
    labels = con.execute('SELECT pkg_no,sign_time,y_total_hours FROM train WHERE ' + condition,
                         [cutoff] if known_only else []).fetchdf()
    if labels.pkg_no.duplicated().any():
        raise ValueError('Duplicate diagnostic label ID')
    if not np.isfinite(labels.y_total_hours).all() or labels.sign_time.isna().any():
        raise ValueError('Invalid diagnostic truth')
    result = inputs.merge(labels, on='pkg_no', how='left', validate='one_to_one')
    if not known_only and result.y_total_hours.isna().any():
        raise ValueError('Incomplete diagnostic truth ID set')
    result['known_at_C'] = result.sign_time < pd.Timestamp(cutoff)
    return result


def _verify_sources(con, baseline):
    expected = baseline.get('source_metadata')
    if expected is None:
        return {'status': 'not_present_in_base_manifest'}
    current = json.loads(con.execute('SELECT document FROM metadata').fetchone()[0])
    sources = current.get('sources', {})
    if set(sources) != set(expected.get('sources', {})):
        raise ValueError('Source metadata mismatch')
    verified = {}
    for name, source in sources.items():
        if source['sha256'] != expected['sources'][name]['sha256']:
            raise ValueError('Source SHA256 differs from baseline: ' + name)
        if fingerprint(source['path']) != {k: source[k] for k in ['path', 'size', 'mtime_ns']}:
            raise ValueError('Source fingerprint changed: ' + name)
        if sha256_file(source['path']) != source['sha256']:
            raise ValueError('Source SHA256 mismatch: ' + name)
        verified[name] = source['sha256']
    return {'status': 'verified', 'sha256': verified}


def generate_diagnostics(con, fold, base_run, out):
    """Write independent CSV/JSON reports, returning their provenance manifest.

    ``con`` is the caller-owned cache connection. ``base_run`` is a completed
    full baseline directory or its ID under runs/. No fitting occurs here.
    Existing nonempty output directories are rejected to preserve prior runs.
    """
    guard_fold(fold)  # Must precede configuration, source and output access.
    config = load_config()
    guard_fold(fold, config)
    base = Path(base_run)
    if not base.is_absolute() and len(base.parts) == 1:
        base = ROOT / 'runs' / base
    base = base.resolve()
    out = Path(out).resolve()
    if out == base or base in out.parents:
        raise ValueError('Diagnostics require an independent output directory')
    if out.exists() and any(out.iterdir()):
        raise FileExistsError('Diagnostic output directory must be empty: ' + str(out))
    out.mkdir(parents=True, exist_ok=True)
    manifest = dict(fold=fold, base_run=str(base), status='running', f3='sealed',
                    calibration_allowed=False, models_trained=False,
                    diagnostic_future='Complete Q truth is retrospective only; never calibration input.',
                    residual_definition='y_total_hours - pred_hours; quantiles use inverted_cdf',
                    age_definition='floor((C - issue_time) / 24 hours)',
                    known_definition='sign_time < C (strict)',
                    provider_penalty_definition='500 * max(provider severe_n / provider n_evaluated - 0.03, 0)',
                    severe_rate_penalty_component='500 * subgroup severe_n / provider n_evaluated; sums BEFORE one provider allowance',
                    severe_penalty_allocation='provider severe penalty * subgroup severe_n / provider severe_n; descriptive allocation, not subgroup score')
    dump(out / 'manifest.json', manifest)
    try:
        baseline = json.loads((base / 'manifest.json').read_text())
        if baseline.get('fold') != fold or baseline.get('status') != 'success' or baseline.get('smoke', False):
            raise ValueError('A successful full baseline of the requested fold is required')
        if baseline['times'] != config['folds'][fold]:
            raise ValueError('Baseline cutoff configuration mismatch')
        manifest['base_manifest_sha256'] = sha256_file(base / 'manifest.json')
        manifest['source_verification'] = _verify_sources(con, baseline)
        manifest['prediction_sha256'] = {}
        for model in ['B0', 'B2']:
            for split in ['Q', 'V']:
                for strategy in ['raw', '14']:
                    name = f'{model}_{split}_{strategy}.csv.gz'
                    digest = sha256_file(base / name)
                    if digest != baseline.get('prediction_sha256', {}).get(name):
                        raise ValueError('Prediction SHA256 mismatch: ' + name)
                    if name in baseline.get('artifacts', {}) and digest != baseline['artifacts'][name]:
                        raise ValueError('Artifact SHA256 mismatch: ' + name)
                    manifest['prediction_sha256'][name] = digest
        times = config['folds'][fold]
        cutoff = times['C']
        p = predicates(times)
        inputs = {split: _load_members(con, p[key], cutoff, baseline['memberships'][key], split)
                  for split, key in [('Q', 'calibration_candidates'), ('V', 'outer')]}
        if set(inputs['Q'].pkg_no) & set(inputs['V'].pkg_no):
            raise ValueError('Q/V source ID overlap')
        manifest['memberships'] = {split: dict(count=len(frame), id_sha256=_id_hash(frame.pkg_no))
                                   for split, frame in inputs.items()}
        predictions = {}
        # Every source hash and every prediction ID is checked before any truth.
        for model in ['B0', 'B2']:
            for split in ['Q', 'V']:
                for strategy in ['raw', '14']:
                    name = f'{model}_{split}_{strategy}.csv.gz'
                    saved = pd.read_csv(base / name, dtype={'pkg_no': str}, float_precision='round_trip')
                    mapping = validate_predictions(inputs[split].pkg_no.tolist(), saved.to_dict('records'))
                    predictions[model, split, strategy] = inputs[split].pkg_no.map(mapping).to_numpy(float)
        q = _attach_labels(con, inputs['Q'], p['calibration_candidates'], cutoff, known_only=True)
        known_rows = []
        for model in ['B0', 'B2']:
            for strategy in ['raw', '14']:
                q['pred_hours'] = predictions[model, 'Q', strategy]
                known_rows.extend(_q_summary(q, model, strategy))
        _write_table(out, 'q_known', known_rows)
        # Full Q truth is deliberately opened after the known-at-C artifact.
        qfuture = _attach_labels(con, inputs['Q'], p['calibration_candidates'], cutoff, known_only=False)
        v = _attach_labels(con, inputs['V'], p['outer'], cutoff, known_only=False)
        future_rows, provider_rows, provider_future_rows = [], [], []
        for model in ['B0', 'B2']:
            for strategy in ['raw', '14']:
                q['pred_hours'] = predictions[model, 'Q', strategy]
                qfuture['pred_hours'] = predictions[model, 'Q', strategy]
                v['pred_hours'] = predictions[model, 'V', strategy]
                future_rows.extend(_q_summary(qfuture, model, strategy, future=True))
                provider_rows.extend(_provider_summary(q, v, model, strategy, 'Q'))
                provider_rows.extend(_provider_summary(v, q, model, strategy, 'V'))
                provider_future_rows.extend(_provider_summary(qfuture, v, model, strategy, 'Q', future=True))
        _write_table(out, 'provider_0004', provider_rows)
        future = out / 'diagnostic_future'
        _write_table(future, 'q_all', future_rows)
        _write_table(future, 'provider_0004', provider_future_rows)
        manifest.update(status='success', cutoffs=times,
                        artifacts={str(path.relative_to(out)): sha256_file(path)
                                   for path in sorted(out.rglob('*')) if path.is_file() and path.name != 'manifest.json'})
        dump(out / 'manifest.json', manifest)
        return manifest
    except BaseException as exc:
        manifest.update(status='failed', error=str(exc))
        dump(out / 'manifest.json', manifest)
        raise
