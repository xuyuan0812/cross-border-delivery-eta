"""Reusable, cutoff-checked B0/B2 fits for the preregistered fourth study.

The caller guards the development fold before constructing predicates.  This
module reads only the requested fit subset of official ``train`` through the
baseline input/label loaders.  Prediction frames never carry labels.  Optional
early-stopping labels must already have passed the caller's selection cutoff
(which can be later than the fit cutoff).
"""
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .baselines import id_hash, load_inputs, load_labels, save_predictions
from .data import dump, sha256_file
from .features import FeatureEncoder
from .models import FixedQuantiles, fit_booster, load_booster, promise


def _name(value):
    if not isinstance(value, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', value):
        raise ValueError('Unsafe artifact name')
    return value


def _ids(frame, name):
    if 'pkg_no' not in frame:
        raise ValueError(f'Missing {name} IDs')
    ids = frame.pkg_no
    if ids.isna().any() or not ids.map(lambda value: isinstance(value, str) and bool(value)).all():
        raise ValueError(f'Invalid {name} IDs')
    if ids.duplicated().any():
        raise ValueError(f'Duplicate {name} IDs')
    return set(ids)


def _align_labels(frame, labels, name):
    input_ids = _ids(frame, name)
    label_ids = _ids(labels, name + ' label')
    if input_ids != label_ids:
        raise ValueError(f'{name} label ID set mismatch')
    aligned = labels.set_index('pkg_no').loc[frame.pkg_no].reset_index()
    if not {'sign_time', 'y_total_hours'} <= set(aligned.columns):
        raise ValueError(f'Missing {name} label columns')
    y = pd.to_numeric(aligned.y_total_hours, errors='raise').to_numpy(dtype=float)
    if not np.isfinite(y).all() or (y <= 0).any():
        raise ValueError(f'Invalid {name} target')
    aligned['y_total_hours'] = y
    aligned['sign_time'] = pd.to_datetime(aligned.sign_time, errors='raise')
    if aligned.sign_time.isna().any():
        raise ValueError(f'Invalid {name} sign time')
    return aligned


def _validate_elapsed(frame, name):
    elapsed = pd.to_numeric(frame.elapsed_hours, errors='raise').to_numpy(dtype=float)
    if not np.isfinite(elapsed).all() or (elapsed < 0).any():
        raise ValueError(f'Invalid {name} elapsed hours')


def fit_predict(con, fit_where, targets, kind, selection, cfg, out, tag,
                cutoff, offline=False, valid=None):
    """Fit once and return target promises plus persisted audit metadata.

    ``selection`` contains ``params`` and two positive ``rounds`` for B2's
    q90/q97 models.  With ``valid=(inputs, labels)``, those rounds are caps and
    the returned ``rounds`` record the actual saved best iterations.  B0 ignores
    selection.  ``offline=True`` is restricted to a separately named R3 tag;
    it relaxes sign availability only, never issue time or ID isolation.
    """
    _name(tag)
    tokens = set(re.split(r'[^A-Za-z0-9]+', tag.upper()))
    if 'F3' in tokens:
        raise PermissionError('F3 sealed: no model fits in the fourth study')
    if offline and 'R3' not in tokens:
        raise ValueError('Offline labels are permitted only for an explicit R3 tag')
    if kind not in ('B0', 'B2'):
        raise ValueError('Expected B0 or B2')
    if not isinstance(targets, dict) or not targets:
        raise ValueError('At least one prediction target is required')
    cutoff_time = pd.Timestamp(cutoff)
    if pd.isna(cutoff_time):
        raise ValueError('Invalid fit cutoff')
    requested_rounds = []
    if kind == 'B2':
        requested_rounds = list(selection['rounds'])
        if len(requested_rounds) != 2 or any(isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer)) or n <= 0 for n in requested_rounds):
            raise ValueError('B2 requires two positive integer rounds')
        requested_rounds = [int(n) for n in requested_rounds]
    if valid is not None and kind != 'B2':
        raise ValueError('Early stopping is available only for B2')

    # Apply the same whitelist even when B0 uses only provider and elapsed time.
    enc = FeatureEncoder()
    prediction_ids = set()
    for name, frame in targets.items():
        _name(name)
        enc._check(frame)
        prediction_ids.update(_ids(frame, name))
        _validate_elapsed(frame, name)

    train = load_inputs(con, fit_where)
    enc._check(train)
    if train.empty:
        raise ValueError('Empty fit subset')
    train_ids = _ids(train, 'fit')
    if train_ids & prediction_ids:
        raise ValueError('Training/prediction ID overlap')
    _validate_elapsed(train, 'fit')
    issues = pd.to_datetime(train.issue_time, errors='raise')
    if not (issues < cutoff_time).all():
        raise ValueError('Fit issue time unavailable at cutoff')
    # Alignment is explicit even though load_inputs sorts IDs; SQL row order is
    # not a contract and must never determine feature/label correspondence.
    labels = _align_labels(train, load_labels(con, fit_where), 'fit')
    future_sign_count = int((labels.sign_time >= cutoff_time).sum())
    if not offline and future_sign_count:
        raise ValueError('Fit label unavailable at cutoff')

    valid_inputs = valid_labels = None
    if valid is not None:
        valid_inputs, valid_labels = valid
        enc._check(valid_inputs)
        if valid_inputs.empty:
            raise ValueError('Empty validation subset')
        if _ids(valid_inputs, 'validation') & train_ids:
            raise ValueError('Training/validation ID overlap')
        _validate_elapsed(valid_inputs, 'validation')
        valid_labels = _align_labels(valid_inputs, valid_labels, 'validation')

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    encoder_path = out / f'{tag}_encoder.json'
    fit_started = time.perf_counter()
    enc.fit(train)
    fit_seconds = time.perf_counter() - fit_started
    enc.save(encoder_path)
    restored_encoder = FeatureEncoder.load(encoder_path)
    model_paths = []
    rounds = []
    predictions = {}

    if kind == 'B0':
        fit_started = time.perf_counter()
        model = FixedQuantiles().fit(train.lgs_company_nm, labels.y_total_hours)
        fit_seconds += time.perf_counter() - fit_started
        path = out / f'{tag}_B0.json'
        model.save(path)
        model_paths.append(path)
        restored_model = FixedQuantiles.load(path)
        for name, frame in targets.items():
            pd.testing.assert_frame_equal(enc.transform(frame.iloc[:1000]), restored_encoder.transform(frame.iloc[:1000]))
            pred = model.predict(frame.lgs_company_nm, frame.elapsed_hours)
            np.testing.assert_array_equal(pred, restored_model.predict(frame.lgs_company_nm, frame.elapsed_hours))
            predictions[name] = pred
    else:
        x = enc.transform(train)
        y = labels.y_total_hours.to_numpy() - train.elapsed_hours.to_numpy()
        validation = None if valid is None else (
            enc.transform(valid_inputs),
            valid_labels.y_total_hours.to_numpy() - valid_inputs.elapsed_hours.to_numpy(),
        )
        target_x = {name: enc.transform(frame) for name, frame in targets.items()}
        raw = {name: [] for name in targets}
        for index, alpha in enumerate((.9, .97)):
            fit_started = time.perf_counter()
            model = fit_booster(x, y, enc.categorical, selection['params'], cfg,
                                'quantile', alpha=alpha, valid=validation,
                                rounds=requested_rounds[index])
            fit_seconds += time.perf_counter() - fit_started
            best = int(model.best_iteration or model.current_iteration())
            rounds.append(best)
            path = out / f'{tag}_B2_q{int(alpha * 100)}.txt'
            model.save_model(str(path), num_iteration=best)
            model_paths.append(path)
            restored_model = load_booster(path)
            for name, frame in targets.items():
                if frame.empty:
                    pred = np.empty(0, dtype=float)
                else:
                    pred = model.predict(target_x[name], num_iteration=best, num_threads=cfg['num_threads'])
                    loaded_pred = restored_model.predict(restored_encoder.transform(frame), num_threads=cfg['num_threads'])
                    np.testing.assert_array_equal(pred, loaded_pred)
                raw[name].append(pred)
        for name, frame in targets.items():
            predictions[name] = promise('B2', frame.elapsed_hours, *raw[name], epsilon=cfg.get('epsilon', 1e-6))

    prediction_paths = {}
    for name, frame in targets.items():
        path = out / f'{tag}_{name}_raw.csv.gz'
        save_predictions(path, frame, predictions[name])
        saved = pd.read_csv(path, dtype={'pkg_no': str}, keep_default_na=False,
                            float_precision='round_trip')
        if saved.pkg_no.tolist() != frame.pkg_no.tolist():
            raise ValueError('Prediction reload ID/order mismatch')
        np.testing.assert_array_equal(saved.pred_hours.to_numpy(dtype=float), predictions[name])
        prediction_paths[name] = str(path)

    membership = dict(n=len(train), count=len(train), id_sha256=id_hash(train.pkg_no),
                      by_provider={str(k): int(v) for k, v in train.lgs_company_nm.value_counts().sort_index().items()},
                      predicate=fit_where,
                      fingerprint_definition='sha256(sorted UTF-8 pkg_no + newline)')
    source_semantics = ('official train only; issue < cutoff; offline R3 complete eventual labels, including sign >= cutoff'
                        if offline else 'official train only; issue < cutoff and sign < cutoff')
    metadata = dict(kind=kind, tag=tag, cutoff=cutoff_time.isoformat(), offline=bool(offline),
                    fit_membership=membership, max_sign_time=labels.sign_time.max().isoformat(),
                    max_issue_time=issues.max().isoformat(), future_sign_count=future_sign_count,
                    rounds=rounds, requested_rounds=requested_rounds, fit_seconds=fit_seconds,
                    source_pool=dict(table='train', predicate=fit_where, semantics=source_semantics),
                    encoder=str(encoder_path), models=[str(path) for path in model_paths],
                    predictions=prediction_paths, model_reload_exact=True, prediction_reload_exact=True,
                    targets={name: dict(n=len(frame), id_sha256=id_hash(frame.pkg_no)) for name, frame in targets.items()},
                    validation=None if valid is None else dict(n=len(valid_inputs), id_sha256=id_hash(valid_inputs.pkg_no),
                        label_availability='selection cutoff validated by caller; not the fit cutoff'),
                    selection=selection)
    metadata['artifact_sha256'] = {path.name: sha256_file(path) for path in [encoder_path, *model_paths, *(Path(p) for p in prediction_paths.values())]}
    dump(out / f'{tag}_metadata.json', metadata)
    return predictions, metadata
