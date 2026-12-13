"""Freeze the verified V3 variant and predict the complete official test cohort."""
from __future__ import annotations

import argparse
import gc
import json
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from f4.data import dump, open_cache, sha256_file
from f4.v2.cleaning import SNAPSHOT_DATES
from f4.v2.features import build_strict_e2_cache
from f4.v2.models import DEFAULT_LGB_PARAMS
from scripts.run_v3_experiments import _estimate_causal_drift_vol
from scripts.run_v3_migration import (
    SELECTION, VARIANTS, fit_calibrator, fit_full, fitted_rounds, forecasts, load_features, local_run,
    raw_target, read_oof, route_offsets, selection_audit, source_snapshot,
)
from scripts.run_v3_replacement import fit_model, historical_blocks, interval, members, now, read_json
from scripts.submission_freeze import validate_csv, write_csv

EXPECTED_TEST = 911415
TEST_CUTOFF = pd.Timestamp("2026-09-21")
NEW_CHANNELS = {"CH_0051", "CH_0053"}
MIGRATION_IMPLEMENTATION = {
    "scripts/run_v3_migration.py", "scripts/run_v3_replacement.py", "scripts/run_v3_experiments.py",
    "scripts/check_b0_migration.py", "scripts/submission_freeze.py", "requirements.lock.txt",
}


def migration_audit(directory, selection):
    manifest = read_json(directory / "manifest.json")
    evaluation = directory / "evaluation"
    decision_path = evaluation / "decision.json"
    decision = read_json(decision_path)
    audit_path = evaluation / "independent_verification.json"
    audit = read_json(audit_path)
    if (manifest["status"] != "predictions_ready" or manifest["smoke"]
            or manifest["selection_sha256"] != selection or decision["selected"] not in VARIANTS
            or audit["status"] != "passed" or audit["selected"] != decision["selected"]
            or audit["route_floor_passed"] != decision["route_floor_passed"]
            or audit["decision_sha256"] != sha256_file(decision_path)):
        raise ValueError("Complete independently checked V3 transfer required")
    for relative, digest in manifest["fingerprints"].items():
        numerical = relative in MIGRATION_IMPLEMENTATION or relative.startswith(("f4/", "config/"))
        if (sha256_file(directory / "snapshot" / relative) != digest
                or (numerical and sha256_file(ROOT / relative) != digest)):
            raise ValueError(f"Registered transfer source differs: {relative}")
    if not MIGRATION_IMPLEMENTATION <= set(manifest["fingerprints"]):
        raise ValueError("Migration source inventory is incomplete")
    return manifest, decision, sha256_file(audit_path)


def new_channel_mask(target):
    return (target.lgs_company_nm.eq("LSP_0001") & target.shpp_chnl.isin(NEW_CHANNELS)
            & target.physical_route).to_numpy()


def final_predictions(calibrator, raw, target, route):
    base = forecasts(calibrator, raw, target)
    if not route["adopted"]:
        return base
    mask = new_channel_mask(target)
    changed = forecasts(calibrator, raw, target, {"LSP_0001": route["offset"]})
    return np.where(mask, changed, base)


def run(directory, replacement, migration):
    parent = selection_audit(replacement)
    migration_meta, decision, audit_hash = migration_audit(migration, parent)
    config = migration_meta["config"]
    mode = decision["selected"]
    cutoff = TEST_CUTOFF
    blocks = historical_blocks(cutoff, config["calibration_days_before_cutoff"])
    DEFAULT_LGB_PARAMS["num_threads"] = config["model_threads"]
    directory.mkdir()
    manifest = dict(status="running", started=now(), strategy=SELECTION, training_variant=mode, config=config,
                    cutoff=str(cutoff), selection_sha256=parent, migration_audit_sha256=audit_hash,
                    migration_sha256=sha256_file(migration / "evaluation/decision.json"), uploaded=False)
    dump(directory / "manifest.json", manifest)
    try:
        manifest["fingerprints"] = source_snapshot(directory)
        for path in (Path(__file__).resolve(), ROOT / "scripts/verify_v3_submission.py"):
            relative = path.relative_to(ROOT)
            target_path = directory / "snapshot" / relative
            target_path.parent.mkdir(parents=True, exist_ok=True)
            target_path.write_bytes(path.read_bytes())
            manifest["fingerprints"][str(relative)] = sha256_file(path)
        cache = directory / "strict_e2.duckdb"
        dates = [pd.Timestamp(date) for date in SNAPSHOT_DATES if pd.Timestamp(date) < cutoff]
        build_strict_e2_cache(cache, [*dates, cutoff, *(start for start, _ in blocks)], cutoff, config["cache_threads"])
        with open_cache(ROOT / "cache/data.duckdb", verify_sources=True) as con:
            con.execute(f"SET threads={config['cache_threads']}")
            manifest["data"] = json.loads(con.execute("SELECT document FROM metadata").fetchone()[0])["sources"]
            if manifest["data"] != migration_meta["data"]:
                raise ValueError("Licensed input bytes differ from the transfer run")
            excluded = ", ".join(f"DATE '{pd.Timestamp(date).date()}'" for date in config["train_exclude_pay_dates"])
            fit_where = f"CAST(pay_time AS DATE) NOT IN ({excluded})"
            historic, round_history = [], []
            for index, (start, end) in enumerate(blocks, 1):
                where = f"({interval(start, end)}) AND ({fit_where})"
                features = load_features("train", where, config, cache, start)
                raw, rounds, meta = fit_model(con, start, start, config, cache, features, directory,
                                              f"block{index}", fit_where)
                path = directory / f"block{index}_predictions.npz"
                np.savez_compressed(path, pkg_no=features.pkg_no.to_numpy(dtype=str), base_total=raw["base_total"],
                                    cdf_total=raw["cdf_total"], cdf_alphas=raw["cdf_alphas"])
                historic.append(dict(fit=meta, target=dict(**members(features), predicate=where),
                                     prediction_sha256=sha256_file(path)))
                round_history.append(rounds)
                del features, raw
                gc.collect()
            oof, labels, oof_pred = read_oof(con, directory, cutoff, config, full_labels=mode == "full_refit")
            target = load_features("test", "TRUE", config, cache, cutoff)
            rows = raw_target(con, "test", "TRUE", target)
            expected = con.execute("SELECT count(*) FROM test WHERE pay_time < ? OR issue_time < ?",
                                   [cutoff, cutoff]).fetchone()[0]
            if len(rows) != EXPECTED_TEST or expected:
                raise ValueError("Official test population violates the frozen prediction cutoff")
            drift = _estimate_causal_drift_vol("S", str(cutoff))
            calibrator, payload = fit_calibrator(oof, labels, oof_pred, cutoff, rows, config, mode == "full_refit", drift)
            dump(directory / "calibration.json", dict(payload, cohort=members(oof),
                 observed=members(labels.loc[labels.sign_time < cutoff]), label_cutoff=str(cutoff),
                 label_mode="offline_complete" if mode == "full_refit" else "right_censored_at_cutoff"))
            route = dict(allowed_by_proxy=decision["route_floor_passed"], adopted=False, support=0,
                         new_channels_n=int((rows.lgs_company_nm.eq("LSP_0001") & rows.shpp_chnl.isin(NEW_CHANNELS)).sum()),
                         physically_matched=int(new_channel_mask(rows).sum()))
            if route["allowed_by_proxy"] and route["physically_matched"]:
                proposed, supports = route_offsets(oof, labels, oof_pred, rows, cutoff, drift,
                                                   config["drift_scale"], ["LSP_0001"])
                route["support"] = supports["LSP_0001"]
                if "LSP_0001" in proposed:
                    route.update(adopted=True, offset=proposed["LSP_0001"])
            dump(directory / "route_check.json", route)
            del oof, labels, oof_pred
            gc.collect()
            rounds = fitted_rounds(round_history)
            if mode == "known":
                raw, _, training = fit_model(con, blocks[-1][1], cutoff, config, cache, target, directory,
                                              "target_model", fit_where, rounds)
                model_dir = "target_model"
            else:
                raw, training = fit_full(con, cutoff, config, cache, target, rounds, directory, False)
                model_dir = "full_model"
            hours = final_predictions(calibrator, raw, rows, route)
            source = rows[["pkg_no", "elapsed_hours"]]
            submission = directory / "submission.csv"
            receipt = write_csv(submission, source, hours)
            if validate_csv(submission, source.iloc[::-1]) != receipt:
                raise ValueError("CSV write-back receipt does not reproduce")
        manifest.update(status="predictions_ready_for_audit", finished=now(), fit=training, model_dir=model_dir,
                        history=historic, route=route, receipt=receipt, cache_sha256=sha256_file(cache),
                        calibration_sha256=sha256_file(directory / "calibration.json"))
        print(json.dumps(receipt, indent=2))
    except BaseException as error:
        manifest.update(status="failed", error=str(error), traceback=traceback.format_exc(), finished=now())
        raise
    finally:
        dump(directory / "manifest.json", manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run-id", "replacement", "migration"):
        parser.add_argument("--" + name, required=True)
    args = parser.parse_args()
    run(local_run(args.run_id), local_run(args.replacement), local_run(args.migration))


if __name__ == "__main__":
    main()
