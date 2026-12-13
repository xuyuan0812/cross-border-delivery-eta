"""Freeze V3 label-transfer forecasts and validate their payment-cohort outcomes."""
from __future__ import annotations

import argparse
import gc
import json
import shutil
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from f4.data import dump, open_cache, sha256_file
from f4.models import load_booster
from f4.scoring import evaluate, guard_fold
from f4.splits import load_config, predicates
from f4.v2.calibration import LagrangianCDFCalibrator, StochasticDriftCalibrator
from f4.v2.features import E2_NUM_COLS, V2Encoder, fetch_dataset
from f4.v2.models import DEFAULT_LGB_PARAMS, DecoupledQuantileModel, V3_QUANTILE_ALPHAS, compute_time_decay_weights
from scripts.check_b0_migration import ROUTE, evaluate_pair
from scripts.run_v3_replacement import (
    CONFIG, FOLD_NAMES, historical_blocks, known_targets, members, now, read_json, sql_time,
)
from scripts.submission_freeze import validate_csv, write_csv

PROTOCOL = ROOT / "docs/v3/14_V3全标签迁移协议.md"
VARIANTS = ("known", "full_old", "full_refit")
SELECTION = "LAGRANG_V3"


def fitted_rounds(history):
    first, second = history
    if set(first) != set(second) or any(set(first[key]) != set(second[key]) for key in first):
        raise ValueError("Historical model inventories differ")
    return {key: {float(alpha): max(50, round(1.10 * (value + second[key][alpha]) / 2))
                  for alpha, value in rounds.items()} for key, rounds in first.items()}


def apply_route(frame, base_offsets, offsets, fallback, proposed):
    amended = np.array(base_offsets, dtype=float, copy=True)
    for provider, amount in proposed.items():
        mask = frame.physical_route.to_numpy(dtype=bool) & frame.lgs_company_nm.eq(provider).to_numpy()
        old = offsets.get(provider, fallback)
        amended[mask] += max(0., amount - old)
    return amended


def selection_audit(directory):
    path = directory / "evaluation/independent_verification.json"
    audit = read_json(path)
    if (audit["status"] != "passed" or audit["selection"] != SELECTION
            or audit["metrics_sha256"] != sha256_file(directory / "evaluation/metrics.json")
            or audit["decision_sha256"] != sha256_file(directory / "evaluation/decision.json")):
        raise ValueError("Independently verified strict V3 selection required")
    for fold in FOLD_NAMES:
        manifest = read_json(directory / fold / "manifest.json")
        if any(sha256_file(ROOT / name) != digest for name, digest in manifest["fingerprints"].items()):
            raise ValueError("The selected model's frozen sources have changed")
    return sha256_file(path)


def source_snapshot(directory):
    paths = [PROTOCOL, CONFIG, Path(__file__).resolve(), ROOT / "requirements.lock.txt",
             *sorted((ROOT / "scripts").glob("*v3*.py")),
             *sorted((ROOT / "f4").glob("*.py")), *sorted((ROOT / "f4/v2").glob("*.py")),
             ROOT / "scripts/check_b0_migration.py", ROOT / "scripts/submission_freeze.py",
             ROOT / "scripts/verify_f4_submission.py", ROOT / "scripts/assemble_f4_report_evidence.py",
             ROOT / "scripts/render_f4_report.py"]
    result = {}
    for path in set(paths):
        relative = path.relative_to(ROOT)
        target = directory / "snapshot" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        result[str(relative)] = sha256_file(path)
    return dict(sorted(result.items()))


def load_features(table, where, config, cache, clock=None):
    frame = fetch_dataset(table, where, "S", "E2", fixed_asof=str(clock) if clock is not None else None,
                          include_target=False, smooth_mode=config["smooth_mode"],
                          strict_cache=cache, threads=config["cache_threads"])
    members(frame)
    return frame


def restore_model(directory, config):
    meta = read_json(directory / "fit.json")
    model = DecoupledQuantileModel("E2", V3_QUANTILE_ALPHAS, "blend", config["provider_gamma"])
    for business, rounds in meta["rounds"].items():
        data = read_json(directory / f"{business}_encoder.json")
        encoder = V2Encoder("E2")
        if data["feature_cols"] != encoder.feature_cols:
            raise ValueError("Encoder feature ordering changed")
        encoder.vocab = data["vocab"]
        model.encoders[business] = encoder
        bundle = {"__mode__": "blend"}
        for transform in ("lin", "log"):
            bundle[transform] = {}
            for alpha in V3_QUANTILE_ALPHAS:
                booster = load_booster(directory / f"{business}_{transform}_{alpha}.txt")
                booster.params["num_threads"] = config["model_threads"]
                bundle[transform][alpha] = booster
        model.bundles[business] = bundle
        model.best_iters[business] = {float(key): value for key, value in rounds.items()}
    return model, meta


def save_model(model, meta, directory):
    directory.mkdir()
    dump(directory / "fit.json", meta)
    for business, bundle in model.bundles.items():
        encoder = model.encoders[business]
        dump(directory / f"{business}_encoder.json",
             dict(vocab=encoder.vocab, feature_cols=encoder.feature_cols, sparse=meta["sparse"]))
        for transform in ("lin", "log"):
            for alpha, booster in bundle[transform].items():
                booster.save_model(str(directory / f"{business}_{transform}_{alpha}.txt"))


def predict(model, features, meta):
    if set(features.business_tp.unique()) != set(model.bundles):
        raise ValueError("Target business segment not supported by the saved model")
    result = model.predict(features, drop_sparse_cols=meta["sparse"])
    if not np.isfinite(result["cdf_total"]).all():
        raise ValueError("Nonfinite predicted quantiles")
    return result


def raw_target(con, table, where, features):
    raw = con.execute(f"SELECT pkg_no, elapsed_hours, COALESCE(({ROUTE}),FALSE) AS physical_route "
                      f"FROM {table} WHERE {where}").fetchdf()
    if members(raw) != members(features):
        raise ValueError("Target feature membership mismatch")
    return features[["pkg_no", "lgs_company_nm", "shpp_chnl", "route_key"]].merge(raw, on="pkg_no", validate="one_to_one")


def fit_full(con, cutoff, config, cache, target, rounds, out, smoke):
    boundary = sql_time(cutoff)
    where = f"pay_time < {boundary} AND CAST(pay_time AS DATE) <> DATE '2026-08-31'"
    if smoke:
        where += " AND hash(pkg_no)%20=0"
    frames = [load_features("train", f"({where}) AND issue_time {symbol} {boundary}", config, cache, frozen)
              for symbol, frozen in (("<", None), (">=", cutoff))]
    order = pd.concat(frames, ignore_index=True).sort_values(["pay_time", "pkg_no"]).reset_index(drop=True)
    del frames
    if order.pkg_no.isin(target.pkg_no).any():
        raise ValueError("Training overlaps payment evaluation")
    labels = con.execute(f"SELECT pkg_no,remaining_hours FROM train WHERE {where}").fetchdf()
    if members(order) != members(labels):
        raise ValueError("Training label membership differs")
    order = order.merge(labels, on="pkg_no", validate="one_to_one")
    sparse = [name for name in E2_NUM_COLS if order[name].notna().mean() < .25]
    model = DecoupledQuantileModel("E2", V3_QUANTILE_ALPHAS, "blend", config["provider_gamma"], config["max_rounds"])
    model.fit(order, "pay_time", str(cutoff), fixed_rounds_by_bt=rounds, drop_sparse_cols=sparse)
    meta = dict(members(order), predicate=where, cutoff=str(cutoff), sparse=sparse, rounds=model.best_iters,
                availability="offline full paid label")
    del order, labels
    gc.collect()
    save_model(model, meta, out / "full_model")
    print("Full-label fit saved", meta["n"], "cutoff", cutoff, flush=True)
    return predict(model, target, meta), meta


def load_calibration(payload):
    cal = LagrangianCDFCalibrator(payload["target_shares"])
    cal.multipliers, cal.offsets, cal.fallback = payload["multipliers"], payload["offsets"], payload["fallback"]
    return cal


def calibration_payload(cal, shares, drift):
    return dict(offsets=cal.offsets, multipliers=cal.multipliers, fallback=cal.fallback,
                target_shares=shares, drift=drift)


def read_oof(con, known_directory, cutoff, config, full_labels=False):
    frames, forecasts = [], []
    for index, (begin, stop) in enumerate(historical_blocks(cutoff, config["calibration_days_before_cutoff"]), 1):
        with np.load(known_directory / f"block{index}_predictions.npz", allow_pickle=False) as recorded:
            ids = pd.DataFrame({"pkg_no": recorded["pkg_no"]})
            frames.append(ids)
            forecasts.append({key: recorded[key] for key in ("base_total", "cdf_total", "cdf_alphas")})
    ids = pd.concat(frames, ignore_index=True)
    members(ids)
    con.register("v3_migration_ids", ids)
    try:
        rows = con.execute(f"""SELECT pkg_no,pay_time,issue_time,elapsed_hours,lgs_company_nm,
                           COALESCE(({ROUTE}),FALSE) AS physical_route
                           FROM train JOIN v3_migration_ids USING (pkg_no)""").fetchdf()
        limits = "" if full_labels else f"WHERE sign_time < {sql_time(cutoff)}"
        labels = con.execute(f"SELECT pkg_no,sign_time,y_total_hours FROM train JOIN v3_migration_ids USING (pkg_no) {limits}").fetchdf()
    finally:
        con.unregister("v3_migration_ids")
    if members(rows) != members(ids):
        raise ValueError("Historical predictions have missing source rows")
    if full_labels and members(labels) != members(ids):
        raise ValueError("Offline labels do not cover the complete calibration cohort")
    rows = ids.merge(rows, on="pkg_no", validate="one_to_one")
    for frame, (begin, stop) in zip(frames, historical_blocks(cutoff, config["calibration_days_before_cutoff"])):
        block = rows.loc[rows.pkg_no.isin(frame.pkg_no)]
        if not (block.issue_time.ge(begin) & block.issue_time.lt(stop)).all():
            raise ValueError("Calibration prediction outside its frozen block")
    pred = dict(base_total=np.concatenate([item["base_total"] for item in forecasts]),
                cdf_total=np.concatenate([item["cdf_total"] for item in forecasts]),
                cdf_alphas=forecasts[0]["cdf_alphas"])
    if any(not np.isfinite(pred[name]).all() for name in pred):
        raise ValueError("Nonfinite saved historical predictions")
    return rows, labels, pred


def fit_calibrator(rows, labels, pred, cutoff, target, config, full_labels, drift):
    shares = target.lgs_company_nm.value_counts(normalize=True).to_dict()
    cal = LagrangianCDFCalibrator(shares, drift_scale=config["drift_scale"], drift_vol_map=drift)
    if full_labels:
        aligned = rows[["pkg_no"]].merge(labels, on="pkg_no", validate="one_to_one")
        values, event = aligned.y_total_hours, None
        weights = compute_time_decay_weights(rows.issue_time, str(cutoff), 10)
    else:
        values, event = known_targets(rows, labels, cutoff)
        weights = None
    cal.fit(rows.lgs_company_nm, values, pred["base_total"], pred["cdf_alphas"], pred["cdf_total"],
            rows.elapsed_hours, event=event, sample_weight=weights)
    return cal, calibration_payload(cal, shares, drift)


def forecasts(cal, raw, target, proposed=None):
    overrides = None
    if proposed:
        base = np.array([cal.offsets.get(key, cal.fallback) for key in target.lgs_company_nm], dtype=float)
        overrides = apply_route(target, base, cal.offsets, cal.fallback, proposed)
    return cal.predict(target.lgs_company_nm, raw["base_total"], raw["cdf_alphas"],
                       raw["cdf_total"], target.elapsed_hours, override_offsets=overrides)


def route_offsets(rows, labels, pred, target, cutoff, drift, scale, providers):
    eligible = labels.loc[labels.sign_time < cutoff, ["pkg_no", "y_total_hours"]]
    source = rows.assign(raw=pred["base_total"]).merge(eligible, on="pkg_no", validate="one_to_one")
    source = source.loc[source.physical_route]
    shares = target.lgs_company_nm.value_counts(normalize=True).to_dict()
    proposed, supports = {}, {}
    for provider in providers:
        other = source.loc[source.lgs_company_nm != provider]
        supports[provider] = len(other)
        if len(other) < 200:
            continue
        cal = StochasticDriftCalibrator({"route": shares[provider]}, drift_scale=scale,
                                       drift_vol_map={"route": drift.get(provider, 20.)})
        cal.fit(np.full(len(other), "route"), other.y_total_hours, other.raw, other.elapsed_hours)
        proposed[provider] = cal.offsets["route"] + 15
    return proposed, supports


def predict_payment(con, directory, source, fold, config, smoke):
    experiment = load_config()
    guard_fold(fold, experiment)
    spec = experiment["folds"][fold]
    cutoff = pd.Timestamp(spec["C"])
    where = predicates(spec)["pay_outer"]
    if smoke:
        where += " AND hash(pkg_no)%257=0"
    cache = source / "strict_e2.duckdb"
    target = load_features("train", where, config, cache, cutoff)
    rows = raw_target(con, "train", where, target)
    model, meta = restore_model(source / "target", config)
    baseline = predict(model, target, meta)
    known_payload = read_json(source / "LAGRANG_V3_calibration.json")
    known_cal = load_calibration(known_payload)
    known_values = forecasts(known_cal, baseline, rows)
    known_raw = baseline
    del model, baseline
    gc.collect()
    rounds = {key: {float(alpha): 3 if smoke else value for alpha, value in items.items()}
              for key, items in meta["rounds"].items()}
    full_raw, full_fit = fit_full(con, cutoff, config, cache, target, rounds, directory, smoke)
    del target
    oof, labels, oof_pred = read_oof(con, source, cutoff, config, full_labels=True)
    if smoke:
        subset = (pd.util.hash_pandas_object(oof.pkg_no, index=False).to_numpy() % 257) == 0
        oof = oof.loc[subset].reset_index(drop=True)
        labels = labels.loc[labels.pkg_no.isin(oof.pkg_no)]
        for field in ("base_total", "cdf_total"):
            oof_pred[field] = oof_pred[field][subset]
    drift = known_payload["drift"]
    new_cal, payload = fit_calibrator(oof, labels, oof_pred, cutoff, rows, config, True, drift)
    proposed, supports = route_offsets(oof, labels, oof_pred, rows, cutoff, drift, config["drift_scale"],
                                       sorted(rows.loc[rows.physical_route, "lgs_company_nm"].unique()))
    receipts = {}
    for variant, cal, values in (("known", known_cal, known_values), ("full_old", known_cal, None),
                                 ("full_refit", new_cal, None)):
        if variant == "known":
            proxy = forecasts(cal, known_raw, rows, proposed)
        else:
            values = forecasts(cal, full_raw, rows)
            proxy = forecasts(cal, full_raw, rows, proposed)
        for name, hours in ((variant, values), (variant + "_route_proxy", proxy)):
            receipts[name] = write_csv(directory / f"{name}.csv", rows, hours)
    dump(directory / "calibration.json", dict(known=known_payload, full_refit=payload, oof=members(oof),
         known_oof=members(labels.loc[labels.sign_time < cutoff]), cutoff=str(cutoff), route_offsets=proposed, supports=supports))
    return dict(cutoff=str(cutoff), target_predicate=where, target=members(rows), full_fit=full_fit, predictions=receipts,
                reference_receipt_sha256=sha256_file(source / "prediction_receipt.json"), sealed_at=now())


def checked_records(path, target, receipt):
    if validate_csv(path, target[["pkg_no", "elapsed_hours"]]) != receipt:
        raise ValueError("Written prediction differs from its receipt")
    return pd.read_csv(path, dtype={"pkg_no": str}, float_precision="round_trip", keep_default_na=False)


def score(directory):
    recorded = read_json(directory / "manifest.json")
    if recorded["status"] != "predictions_ready" or recorded["smoke"]:
        raise ValueError("Complete payment predictions required before score")
    evaluation = directory / "evaluation"
    evaluation.mkdir()
    for name, digest in recorded["fingerprints"].items():
        if sha256_file(directory / "snapshot" / name) != digest:
            raise ValueError("Snapshot does not match migration registration")
    for fold in FOLD_NAMES:
        folder = directory / fold
        for name, receipt in recorded["folds"][fold]["predictions"].items():
            if sha256_file(folder / f"{name}.csv") != receipt["csv_sha256"]:
                raise ValueError("Unsealed forecast")
    dump(evaluation / "score_started.json", dict(started=now()))
    results, proxy, checks = {}, {}, {}
    strategy_names = VARIANTS
    with open_cache(ROOT / "cache/data.duckdb", verify_sources=True) as con:
        experiment = load_config()
        for fold in FOLD_NAMES:
            guard_fold(fold, experiment)
            where = predicates(experiment["folds"][fold])["pay_outer"]
            truth = con.execute(f"SELECT pkg_no,lgs_company_nm,y_total_hours,elapsed_hours, "
                                f"COALESCE(({ROUTE}),FALSE) AS physical_route FROM train WHERE {where}").fetchdf()
            run_meta = recorded["folds"][fold]
            if members(truth) != run_meta["target"] or where != run_meta["target_predicate"]:
                raise ValueError("Complete payment fold membership mismatch")
            results[fold], proxy[fold], checks[fold] = {}, {}, {}
            grouped = truth.to_dict("records")
            mask = truth.physical_route.to_numpy(dtype=bool)
            y = truth.y_total_hours.to_numpy()
            for strategy in strategy_names:
                variants = [strategy, strategy + "_route_proxy"]
                metrics, coverage = [], []
                for name in variants:
                    path = directory / fold / f"{name}.csv"
                    saved = checked_records(path, truth, run_meta["predictions"][name])
                    metrics.append(evaluate(grouped, saved.to_dict("records")))
                    hours = truth[["pkg_no"]].merge(saved, on="pkg_no", validate="one_to_one").pred_hours.to_numpy()
                    coverage.append((float((y[mask] <= hours[mask]).mean()), float((y[mask] - hours[mask] > 24).mean())))
                    checks[fold][name] = dict(n=len(saved), sha256=sha256_file(path))
                results[fold][strategy] = metrics[0]
                proxy[fold][strategy] = dict(n=int(mask.sum()), before_ontime=coverage[0][0], before_severe=coverage[0][1],
                                            after_ontime=coverage[1][0], after_severe=coverage[1][1],
                                            delta_a=metrics[1]["A"] - metrics[0]["A"])
    decision = evaluate_pair(results)
    chosen = [proxy[fold][decision["selected"]] for fold in FOLD_NAMES]
    decision["route_floor_passed"] = bool(
        all(item["after_ontime"] >= item["before_ontime"] and item["after_severe"] <= item["before_severe"]
            and item["delta_a"] <= 10 for item in chosen)
        and np.mean([item["before_severe"] - item["after_severe"] for item in chosen]) >= .01
        and np.mean([item["after_ontime"] for item in chosen]) >= .90
        and np.mean([item["after_severe"] for item in chosen]) <= .03)
    decision["evidence"] = "P1/P2 paid cohorts; paired offline-label sensitivity of selected V3"
    dump(evaluation / "metrics.json", results)
    dump(evaluation / "route_proxy_metrics.json", proxy)
    dump(evaluation / "decision.json", decision)
    dump(evaluation / "independent_verification.json", dict(status="passed", checks=checks,
         decision_sha256=sha256_file(evaluation / "decision.json"), selected=decision["selected"],
         route_floor_passed=decision["route_floor_passed"]))
    print("V3 migration:", decision["selected"], "route floor:", decision["route_floor_passed"], flush=True)


def run(directory, replacement, smoke=False):
    parent = selection_audit(replacement)
    config = read_json(CONFIG)
    DEFAULT_LGB_PARAMS["num_threads"] = config["model_threads"]
    directory.mkdir()
    manifest = dict(status="running", smoke=smoke, created=now(), selection_sha256=parent, config=config, folds={})
    dump(directory / "manifest.json", manifest)
    start = time.monotonic()
    try:
        manifest["fingerprints"] = source_snapshot(directory)
        with open_cache(ROOT / "cache/data.duckdb", verify_sources=True) as con:
            con.execute(f"SET threads={config['cache_threads']}")
            manifest["data"] = json.loads(con.execute("SELECT document FROM metadata").fetchone()[0])["sources"]
            for fold in (("F1",) if smoke else FOLD_NAMES):
                folder = directory / fold
                folder.mkdir()
                print("Starting V3 label migration", fold, "smoke" if smoke else "full", flush=True)
                manifest["folds"][fold] = predict_payment(con, folder, replacement / fold, fold, config, smoke)
                dump(directory / "manifest.json", manifest)
        manifest["status"] = "predictions_ready"
    except BaseException as error:
        manifest.update(status="failed", error=str(error), traceback=traceback.format_exc())
        raise
    finally:
        manifest.update(finished=now(), seconds=time.monotonic() - start)
        dump(directory / "manifest.json", manifest)


def local_run(run_id):
    if not run_id or Path(run_id).name != run_id or run_id in (".", ".."):
        raise ValueError("Unsafe run ID")
    return ROOT / "runs" / run_id


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["smoke", "predict", "score"])
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--replacement", default="v3-replacement-full-20261123-v1")
    args = parser.parse_args()
    directory = local_run(args.run_id)
    if args.phase == "score":
        score(directory)
    else:
        run(directory, local_run(args.replacement), smoke=args.phase == "smoke")


if __name__ == "__main__":
    main()
