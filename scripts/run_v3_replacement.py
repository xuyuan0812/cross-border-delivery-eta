"""Registered full Track S comparison, with separate prediction and scoring."""
from __future__ import annotations

import argparse
import gc
import json
import shutil
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from f4.baselines import id_hash, save_predictions
from f4.calibration import official_metrics
from f4.data import dump, open_cache, sha256_file
from f4.scoring import OFFICIAL, guard_fold
from f4.splits import load_config, predicates
from f4.v2.calibration import AsymmetricJointCalibrator, LagrangianCDFCalibrator
from f4.v2.cleaning import SNAPSHOT_DATES
from f4.v2.features import E2_NUM_COLS, build_strict_e2_cache, fetch_dataset
from f4.v2.models import DEFAULT_LGB_PARAMS, DecoupledQuantileModel, V3_QUANTILE_ALPHAS
from scripts.run_v3_experiments import _compute_ipcw_weights, _estimate_causal_drift_vol

PROTOCOL = ROOT / "docs/v3/11_V3替换与提交冻结协议.md"
CONFIG = ROOT / "config/v3_replacement.json"
SCHEMES = ("C_old_tail", "EXACT", "LAGRANG_V3")
PROVIDERS = {f"LSP_{number:04}" for number in range(1, 9)}
FOLD_NAMES = ("F1", "F2")


def read_json(path):
    return json.loads(Path(path).read_text())


def now():
    return datetime.now(ZoneInfo("Asia/Shanghai")).isoformat()


def historical_blocks(cutoff, offsets):
    dates = [cutoff - pd.Timedelta(days=offset) for offset in offsets]
    if len(dates) != 3 or not dates[0] < dates[1] < dates[2] < cutoff:
        raise ValueError("Invalid forward calibration schedule")
    return list(zip(dates, dates[1:]))


def known_targets(inputs, labels, cutoff):
    if inputs.pkg_no.duplicated().any() or labels.pkg_no.duplicated().any():
        raise ValueError("Duplicate input or label IDs")
    if not labels.pkg_no.isin(inputs.pkg_no).all() or not (labels.sign_time < cutoff).all():
        raise ValueError("Invalid or future supervision")
    observations = inputs[["pkg_no", "pay_time"]].merge(labels, on="pkg_no", how="left", validate="one_to_one")
    event = observations.sign_time.notna().to_numpy()
    lower_bound = (cutoff - observations.pay_time).dt.total_seconds().to_numpy() / 3600
    output = np.where(event, observations.y_total_hours.to_numpy(), lower_bound)
    if not np.isfinite(output).all() or (output < 0).any() or (lower_bound < 0).any():
        raise ValueError("Invalid observed time")
    return output, event.astype(np.int32)


def compare(folds, gates, tie_order=SCHEMES):
    if set(folds) != set(FOLD_NAMES) or any(set(row) != set(SCHEMES) for row in folds.values()):
        raise ValueError("Both full development folds and all strategies are required")
    if any(set(result["groups"]) != PROVIDERS for row in folds.values() for result in row.values()):
        raise ValueError("Every strategy must cover the eight official providers")
    epsilon = gates["comparison_epsilon"]
    records = {}
    for name in SCHEMES:
        scores = [folds[fold][name]["A"] for fold in FOLD_NAMES]
        checks = {}
        for fold in FOLD_NAMES:
            reference, result = folds[fold][SCHEMES[0]], folds[fold][name]
            changes = {group: {
                "severe_increase": result["groups"][group]["severe_rate"] - ref["severe_rate"],
                "ontime_decrease": ref["ontime_rate"] - result["groups"][group]["ontime_rate"],
            } for group, ref in reference["groups"].items()}
            delta = result["A"] - reference["A"]
            checks[fold] = dict(delta_a=delta, providers=changes, passed=(
                delta <= gates["max_fold_a_increase"] + epsilon
                and all(change["severe_increase"] <= gates["max_provider_severe_increase"] + epsilon
                        and change["ontime_decrease"] <= gates["max_provider_ontime_decrease"] + epsilon
                        for change in changes.values())
            ))
        records[name] = dict(mean_a=sum(scores) / 2, worst_a=max(scores), folds=checks)
    baseline = records[SCHEMES[0]]
    winner = SCHEMES[0]
    for name in sorted(SCHEMES[1:], key=tie_order.index):
        record = records[name]
        record["eligible"] = (
            all(fold["passed"] for fold in record["folds"].values())
            and record["mean_a"] < baseline["mean_a"] - epsilon
            and record["worst_a"] < baseline["worst_a"] - epsilon
        )
        previous = records[winner]
        if record["eligible"] and (
            record["mean_a"] < previous["mean_a"] - epsilon
            or (abs(record["mean_a"] - previous["mean_a"]) <= epsilon
                and record["worst_a"] < previous["worst_a"] - epsilon)
        ):
            winner = name
    return dict(selected=winner, comparison=records, gates=gates, evidence="F1/F2 Track S development")


def sql_time(value):
    return f"TIMESTAMP '{pd.Timestamp(value)}'"


def interval(start, end):
    return f"issue_time >= {sql_time(start)} AND issue_time < {sql_time(end)}"


def members(frame):
    if frame.pkg_no.isna().any() or frame.pkg_no.duplicated().any():
        raise ValueError("Missing/duplicate package ID")
    return dict(n=len(frame), id_sha256=id_hash(frame.pkg_no))


def checked_prediction(path, frame):
    pred = pd.read_csv(path, dtype={"pkg_no": str}, float_precision="round_trip", keep_default_na=False)
    if list(pred.columns) != ["pkg_no", "pred_hours"] or members(frame) != members(pred):
        raise ValueError(f"Invalid prediction members: {path}")
    aligned = frame[["pkg_no", "elapsed_hours"]].merge(pred, on="pkg_no", validate="one_to_one")
    hours = aligned.pred_hours.to_numpy(dtype=float)
    if not np.isfinite(hours).all() or (hours < aligned.elapsed_hours.to_numpy() + 1e-6).any():
        raise ValueError(f"Invalid promise or elapsed floor: {path}")
    return hours


def fold_specs():
    experiment = load_config()
    for fold in FOLD_NAMES:
        guard_fold(fold, experiment)
    return experiment["folds"]


def settings():
    cfg = read_json(CONFIG)
    if cfg["folds"] != list(FOLD_NAMES):
        raise ValueError("Only registered F1/F2 can run here")
    return cfg


def source_snapshot(out):
    paths = [PROTOCOL, CONFIG, OFFICIAL, ROOT / "requirements.lock.txt", ROOT / "config/experiment.json",
             Path(__file__).resolve(), ROOT / "scripts/run_v3_experiments.py",
             *sorted((ROOT / "f4").glob("*.py")), *sorted((ROOT / "f4/v2").glob("*.py"))]
    for path in paths:
        target = out / "snapshot" / path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    return {str(path.relative_to(ROOT)): sha256_file(path) for path in paths}


def fit_model(con, before, cutoff, cfg, cache, targets, directory, name, fit_where, rounds=None, smoke=False):
    conditions = f"({fit_where}) AND issue_time < {sql_time(before)} AND pay_time < {sql_time(cutoff)}"
    if smoke:
        conditions += " AND hash(pkg_no) % 20 = 0"
    observed = f"({conditions}) AND sign_time < {sql_time(cutoff)}"
    frame = fetch_dataset("train", observed, "S", cfg["tier"], include_target=False,
                          smooth_mode=cfg["smooth_mode"], strict_cache=cache, threads=cfg["cache_threads"])
    frame.sort_values(["issue_time", "pkg_no"], inplace=True, ignore_index=True)
    if set(frame.pkg_no) & set(targets.pkg_no):
        raise ValueError("Fit/target overlap")
    labels = con.execute(f"SELECT pkg_no, sign_time, y_total_hours, remaining_hours FROM train WHERE {observed}").fetchdf()
    if members(frame) != members(labels) or not (labels.sign_time < cutoff).all():
        raise ValueError("Training label boundary violation")
    frame = frame.merge(labels[["pkg_no", "y_total_hours", "remaining_hours"]], on="pkg_no", validate="one_to_one")
    available = con.execute(f"SELECT pay_time FROM train WHERE {conditions}").fetchdf().pay_time
    weights = _compute_ipcw_weights(frame.y_total_hours.to_numpy(), (cutoff - available).dt.total_seconds().to_numpy()/3600)
    sparse = [column for column in E2_NUM_COLS if frame[column].notna().mean() < .25]
    model = DecoupledQuantileModel(cfg["tier"], V3_QUANTILE_ALPHAS, cfg["target_transform"],
                                  cfg["provider_gamma"], 3 if smoke else cfg["max_rounds"])
    model.fit(frame, "issue_time", str(cutoff), extra_weights=weights,
              fixed_rounds_by_bt=rounds, drop_sparse_cols=sparse)
    if set(model.bundles) != set(targets.business_tp.unique()):
        raise ValueError("Training support/target business types differ")
    meta = dict(members(frame), predicate=observed, cutoff=str(cutoff),
                last_label=str(labels.sign_time.max()), sparse=sparse, rounds=model.best_iters)
    print(name, "fit members", len(frame), "cutoff", cutoff, flush=True)
    del frame, labels, weights
    gc.collect()
    pred = model.predict(targets, drop_sparse_cols=sparse)
    if not np.isfinite(pred["cdf_total"]).all():
        raise ValueError("Nonfinite model prediction")
    model_dir = directory / name
    model_dir.mkdir()
    dump(model_dir / "fit.json", meta)
    for business, bundle in model.bundles.items():
        encoder = model.encoders[business]
        dump(model_dir / f"{business}_encoder.json", dict(vocab=encoder.vocab, feature_cols=encoder.feature_cols, sparse=sparse))
        for transform in ("lin", "log"):
            for alpha, booster in bundle[transform].items():
                booster.save_model(str(model_dir / f"{business}_{transform}_{alpha}.txt"))
    return pred, model.best_iters, meta


def predict_fold(run_dir, fold, smoke=False):
    specs = fold_specs()
    if fold not in FOLD_NAMES or (smoke and fold != "F1"):
        raise PermissionError("Only F1/F2 development runs, with F1 training-only smoke")
    cfg = settings()
    out = run_dir / (fold + ("-smoke" if smoke else ""))
    out.mkdir(parents=True)
    manifest = dict(fold=fold, smoke=smoke, status="running", started=now(), config=cfg)
    dump(out / "manifest.json", manifest)
    start = time.monotonic()
    con = None
    try:
        manifest["fingerprints"] = source_snapshot(out)
        con = open_cache(ROOT / "cache/data.duckdb", verify_sources=True)
        con.execute(f"SET threads={cfg['cache_threads']}")
        manifest["source_data"] = json.loads(con.execute("SELECT document FROM metadata").fetchone()[0])["sources"]
        DEFAULT_LGB_PARAMS["num_threads"] = cfg["model_threads"]
        cutoff, end = (pd.Timestamp(specs[fold][key]) for key in ("C", "E"))
        blocks = historical_blocks(cutoff, cfg["calibration_days_before_cutoff"])
        out_clock = blocks[-1][1] if smoke else cutoff
        archive = read_json(ROOT / "reports/split_manifest.json")["folds"][fold]["sets"]["outer"]
        feature_cache = out / "strict_e2.duckdb"
        dates = [pd.Timestamp(date) for date in SNAPSHOT_DATES if pd.Timestamp(date) < out_clock]
        print(f"Build strict E2 history through {out_clock}", flush=True)
        build_strict_e2_cache(feature_cache, [*dates, out_clock, *(block[0] for block in blocks)],
                              out_clock, cfg["cache_threads"])
        excluded = ", ".join(f"DATE '{pd.Timestamp(date).date()}'" for date in cfg["train_exclude_pay_dates"])
        fit_where = f"CAST(pay_time AS DATE) NOT IN ({excluded})"
        cal_features, cal_outputs, fits, historical_rounds = [], [], [], []
        for index, (begin, stop) in enumerate(blocks):
            query = interval(begin, stop) + f" AND {fit_where}"
            if smoke:
                query += " AND hash(pkg_no) % 20 = 0"
            features = fetch_dataset("train", query, "S", cfg["tier"], fixed_asof=str(begin),
                                     include_target=False, strict_cache=feature_cache,
                                     smooth_mode=cfg["smooth_mode"], threads=cfg["cache_threads"])
            pred, rounds, meta = fit_model(con, begin, begin, cfg, feature_cache, features,
                                           out, f"block{index + 1}", fit_where, smoke=smoke)
            np.savez_compressed(out / f"block{index + 1}_predictions.npz", pkg_no=features.pkg_no.to_numpy(dtype=str),
                                base_total=pred["base_total"], cdf_total=pred["cdf_total"], cdf_alphas=pred["cdf_alphas"])
            meta["target"] = dict(members(features), predicate=query, start=str(begin), end=str(stop))
            cal_features.append(features[["pkg_no", "issue_time", "pay_time", "lgs_company_nm", "elapsed_hours"]])
            cal_outputs.append(pred)
            fits.append(meta)
            historical_rounds.append(rounds)
            del features
        calibration = pd.concat(cal_features, ignore_index=True)
        known = con.execute(f"""SELECT pkg_no, y_total_hours, sign_time FROM train
          WHERE ({interval(blocks[0][0], blocks[-1][1])}) AND ({fit_where}) AND sign_time < {sql_time(out_clock)}
          {'AND hash(pkg_no) % 20 = 0' if smoke else ''}""").fetchdf()
        y_cal, event = known_targets(calibration, known, out_clock)
        base = np.concatenate([item["base_total"] for item in cal_outputs])
        cdf = np.concatenate([item["cdf_total"] for item in cal_outputs])
        alphas = cal_outputs[0]["cdf_alphas"]
        rounds = {business: {alpha: max(50 if not smoke else 1, round(1.10 * (a + historical_rounds[1][business][alpha]) / 2))
                             for alpha, a in first.items()} for business, first in historical_rounds[0].items()}
        outer_where = interval(cutoff, end) if not smoke else interval(out_clock, out_clock + pd.Timedelta(days=1)) + " AND hash(pkg_no) % 20 = 0"
        target = fetch_dataset("train", outer_where, "S", cfg["tier"], fixed_asof=str(out_clock),
                               include_target=False, strict_cache=feature_cache,
                               smooth_mode=cfg["smooth_mode"], threads=cfg["cache_threads"])
        target = target.sort_values("pkg_no").reset_index(drop=True)
        if not smoke and members(target) != dict(n=archive["count"], id_sha256=archive["id_sha256"]):
            raise ValueError("Outer labels-free membership differs from frozen fold")
        pred, _, final_fit = fit_model(con, blocks[-1][1], out_clock, cfg, feature_cache, target,
                                       out, "target", fit_where, rounds, smoke)
        target["elapsed_hours"] = target[["pkg_no"]].merge(
            con.execute("SELECT pkg_no, elapsed_hours FROM train WHERE " + outer_where).fetchdf(),
            on="pkg_no", validate="one_to_one").elapsed_hours
        e_cal_raw = con.execute(f"SELECT pkg_no, elapsed_hours FROM train WHERE ({interval(blocks[0][0], blocks[-1][1])}) AND ({fit_where})").fetchdf()
        e_cal = calibration[["pkg_no"]].merge(e_cal_raw, on="pkg_no", validate="one_to_one").elapsed_hours
        drift = _estimate_causal_drift_vol("S", str(out_clock))
        share = target.lgs_company_nm.value_counts(normalize=True).to_dict()
        exact = AsymmetricJointCalibrator().fit(calibration.lgs_company_nm, y_cal, base, e_cal, event=event)
        lag = LagrangianCDFCalibrator(share, drift_scale=cfg["drift_scale"], drift_vol_map=drift).fit(
            calibration.lgs_company_nm, y_cal, base, alphas, cdf, e_cal, event=event)
        for name, calibrator in [("EXACT", exact), ("LAGRANG_V3", lag)]:
            arguments = () if name == "EXACT" else (pred["cdf_alphas"], pred["cdf_total"])
            values = calibrator.predict(target.lgs_company_nm, pred["base_total"], *arguments, target.elapsed_hours)
            path = out / f"{name}.csv.gz"
            save_predictions(path, target, values)
            np.testing.assert_array_equal(checked_prediction(path, target), values)
            dump(out / f"{name}_calibration.json", dict(offsets=calibrator.offsets, fallback=calibrator.fallback,
                 multipliers=getattr(calibrator, "multipliers", None), drift=drift, target_shares=share))
        if not smoke:
            original = ROOT / "runs" / cfg["baseline_runs"][fold]
            src = original / "C_old_tail_V.csv.gz"
            frozen_manifest = read_json(original / "manifest.json")
            if sha256_file(src) != frozen_manifest["artifacts"][src.name]:
                raise ValueError("Frozen baseline prediction changed")
            dest = out / "C_old_tail.csv.gz"
            shutil.copyfile(src, dest)
            checked_prediction(dest, target)
            manifest["baseline_source"] = str(src.relative_to(ROOT))
        dump(out / "prediction_receipt.json", dict(saved_at=now(), outer=members(target),
             files={path.name: sha256_file(path) for path in sorted(out.glob("*.csv.gz"))}))
        manifest.update(status="predictions_ready", fits=[*fits, final_fit], outer_predicate=outer_where,
                        calibration=dict(members(calibration), known=members(known), label_cutoff=str(out_clock)),
                        receipt_sha256=sha256_file(out / "prediction_receipt.json"))
    except BaseException as error:
        manifest.update(status="failed", error=str(error), traceback=traceback.format_exc())
        raise
    finally:
        if con is not None:
            con.close()
        manifest.update(finished=now(), seconds=time.monotonic()-start)
        dump(out / "manifest.json", manifest)


def score_run(run_dir):
    out = run_dir / "evaluation"
    if out.exists():
        raise FileExistsError(out)
    specs = fold_specs()
    frozen = read_json(ROOT / "reports/split_manifest.json")
    registrations = []
    for fold in FOLD_NAMES:
        folder = run_dir / fold
        meta = read_json(folder / "manifest.json")
        receipt_path = folder / "prediction_receipt.json"
        if meta["status"] != "predictions_ready" or meta["smoke"] or meta["fold"] != fold:
            raise ValueError("Complete frozen predictions required for both folds")
        if sha256_file(receipt_path) != meta["receipt_sha256"]:
            raise ValueError("Prediction receipt changed")
        receipt = read_json(receipt_path)
        if set(receipt["files"]) != {f"{name}.csv.gz" for name in SCHEMES}:
            raise ValueError("Unexpected strategy set")
        for name, expected_hash in receipt["files"].items():
            if sha256_file(folder / name) != expected_hash:
                raise ValueError("Frozen prediction changed")
        if any(sha256_file(ROOT / name) != expected_hash for name, expected_hash in meta["fingerprints"].items()):
            raise ValueError("Registered implementation or scoring sources changed")
        expected = frozen["folds"][fold]["sets"]["outer"]
        if receipt["outer"] != dict(n=expected["count"], id_sha256=expected["id_sha256"]):
            raise ValueError("Receipt does not cover full frozen outer members")
        registrations.append((fold, folder, receipt))
    out.mkdir()
    dump(out / "score_started.json", dict(started=now(), run=str(run_dir)))
    results = {}
    with open_cache(ROOT / "cache/data.duckdb", verify_sources=True) as con:
        for fold, folder, receipt in registrations:
            truth = con.execute("SELECT pkg_no,lgs_company_nm,issue_time,elapsed_hours,y_total_hours FROM train WHERE "
                                + predicates(specs[fold])["outer"]).fetchdf()
            if members(truth) != receipt["outer"]:
                raise ValueError("Outer truth ID set differs")
            results[fold] = {}
            for name in SCHEMES:
                values = checked_prediction(folder / f"{name}.csv.gz", truth)
                results[fold][name] = official_metrics(truth.lgs_company_nm, truth.y_total_hours, values)
    cfg = settings()
    decision = compare(results, cfg["gates"], cfg["tie_order"])
    dump(out / "metrics.json", results)
    dump(out / "decision.json", decision)
    providers, comparison = [], []
    for fold, strategies in results.items():
        for name, record in strategies.items():
            comparison.append(dict(fold=fold, strategy=name, **{k: v for k, v in record.items() if k != "groups"}))
            providers.extend(dict(fold=fold, strategy=name, provider=group, **stats)
                             for group, stats in record["groups"].items())
    pd.DataFrame(comparison).to_csv(out / "comparison.csv", index=False)
    pd.DataFrame(providers).to_csv(out / "providers.csv", index=False)
    print("Selection:", decision["selected"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["smoke", "predict", "score"])
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    if Path(args.run_id).name != args.run_id or args.run_id in ("", ".", ".."):
        raise ValueError("Unsafe run ID")
    out = ROOT / "runs" / args.run_id
    if args.phase == "score":
        score_run(out)
    else:
        out.mkdir(exist_ok=False)
        for fold in (("F1",) if args.phase == "smoke" else FOLD_NAMES):
            predict_fold(out, fold, smoke=args.phase == "smoke")


if __name__ == "__main__":
    main()
