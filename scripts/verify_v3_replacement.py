"""Independently verify frozen Track S files and registered membership."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from f4.data import dump, open_cache, sha256_file
from f4.scoring import evaluate, guard_fold
from f4.splits import load_config, predicates, summarize
from scripts.run_v3_replacement import (
    FOLD_NAMES, PROVIDERS, SCHEMES, compare, historical_blocks, interval, members, read_json, sql_time,
)


def identical_members(expected, actual):
    keys = ("n", "id_sha256")
    if any(expected[key] != actual[key] for key in keys):
        raise ValueError("Membership disagrees with registered provenance")


def verify(directory):
    config = load_config()
    for fold in FOLD_NAMES:
        guard_fold(fold, config)
    frozen = read_json(ROOT / "reports/split_manifest.json")
    exposure = read_json(directory / "evaluation/score_started.json")["started"]
    recorded = read_json(directory / "evaluation/metrics.json")
    checks, recalculated = {}, {}
    registered_config = None
    registered_fingerprints = None
    with open_cache(ROOT / "cache/data.duckdb", verify_sources=True) as con:
        sources = json.loads(con.execute("SELECT document FROM metadata").fetchone()[0])["sources"]
        for fold in FOLD_NAMES:
            folder = directory / fold
            manifest, receipt = (read_json(folder / name) for name in ("manifest.json", "prediction_receipt.json"))
            if manifest["fold"] != fold or manifest["smoke"] or manifest["status"] != "predictions_ready":
                raise ValueError("Unexpected run status")
            if manifest["source_data"] != sources:
                raise ValueError("Stored provenance differs from verified data")
            if registered_config is None:
                registered_config = manifest["config"]
                registered_fingerprints = manifest["fingerprints"]
            elif manifest["config"] != registered_config or manifest["fingerprints"] != registered_fingerprints:
                raise ValueError("Folds used different registered implementations or parameters")
            if sha256_file(folder / "prediction_receipt.json") != manifest["receipt_sha256"]:
                raise ValueError("Prediction receipt drift")
            if not receipt["saved_at"] <= manifest["finished"] < exposure:
                raise ValueError("Scores must follow frozen predictions for both folds")
            for name, digest in manifest["fingerprints"].items():
                if sha256_file(folder / "snapshot" / name) != digest:
                    raise ValueError(f"Snapshot mismatch: {name}")
            expected = frozen["folds"][fold]["sets"]["outer"]
            identical_members(dict(n=expected["count"], id_sha256=expected["id_sha256"]), receipt["outer"])
            if set(receipt["files"]) != {f"{name}.csv.gz" for name in SCHEMES}:
                raise ValueError("Unexpected prediction inventory")
            cutoff = pd.Timestamp(config["folds"][fold]["C"])
            blocks = historical_blocks(cutoff, registered_config["calibration_days_before_cutoff"])
            if len(manifest["fits"]) != len(blocks) + 1:
                raise ValueError("Unexpected model inventory")
            calibration_ids, known_ids, fit_audit = [], [], []
            for index, fit in enumerate(manifest["fits"]):
                stats = summarize(con, fit["predicate"])
                identical_members(dict(n=stats["count"], id_sha256=stats["id_sha256"]), fit)
                if not pd.Timestamp(fit["last_label"]) < pd.Timestamp(fit["cutoff"]):
                    raise ValueError("Future training label in manifest")
                if index < len(blocks):
                    target = fit["target"]
                    begin, stop = blocks[index]
                    if (pd.Timestamp(target["start"]), pd.Timestamp(target["end"])) != (begin, stop) or pd.Timestamp(fit["cutoff"]) != begin:
                        raise ValueError("Historical model did not freeze at its registered block start")
                    stats = summarize(con, target["predicate"])
                    identical_members(dict(n=stats["count"], id_sha256=stats["id_sha256"]), target)
                    invalid_fit = con.execute(f"SELECT count(*) FROM train WHERE ({fit['predicate']}) "
                                              f"AND (issue_time >= {sql_time(begin)} OR pay_time >= {sql_time(begin)} "
                                              f"OR sign_time >= {sql_time(begin)})").fetchone()[0]
                    invalid = con.execute(f"SELECT count(*) FROM train WHERE ({target['predicate']}) "
                                          f"AND (({fit['predicate']}) OR NOT ({interval(begin, stop)}))").fetchone()[0]
                    if invalid or invalid_fit:
                        raise ValueError("In-sample or out-of-window calibration membership")
                    with np.load(folder / f"block{index + 1}_predictions.npz", allow_pickle=False) as saved:
                        ids = saved["pkg_no"]
                        identical_members(target, members(pd.DataFrame({"pkg_no": ids})))
                        if not np.isfinite(saved["base_total"]).all() or not np.isfinite(saved["cdf_total"]).all():
                            raise ValueError("Nonfinite saved calibration predictions")
                        calibration_ids.extend(ids.tolist())
                    known_ids.extend(con.execute(
                        f"SELECT pkg_no FROM train WHERE ({target['predicate']}) AND sign_time < {sql_time(cutoff)}"
                    ).fetchdf().pkg_no.tolist())
                else:
                    if "target" in fit:
                        raise ValueError("Unexpected target block on the outer model")
                    outer = predicates(config["folds"][fold])["outer"]
                    invalid = con.execute(f"SELECT count(*) FROM train WHERE ({fit['predicate']}) AND "
                                          f"(({outer}) OR sign_time >= {sql_time(cutoff)} "
                                          f"OR issue_time >= {sql_time(blocks[-1][1])})").fetchone()[0]
                    if invalid or pd.Timestamp(fit["cutoff"]) != cutoff:
                        raise ValueError("Outer model crossed its registered fit boundary")
                fit_audit.append(dict(n=fit["n"], id_sha256=fit["id_sha256"], cutoff=fit["cutoff"],
                                      verified_time_boundary=True))
            calibration = manifest["calibration"]
            identical_members(calibration, members(pd.DataFrame({"pkg_no": calibration_ids})))
            identical_members(calibration["known"], members(pd.DataFrame({"pkg_no": known_ids})))
            if pd.Timestamp(calibration["label_cutoff"]) != cutoff:
                raise ValueError("Calibration label cutoff differs from the registered boundary")
            truth = con.execute("SELECT pkg_no, lgs_company_nm, y_total_hours, elapsed_hours FROM train WHERE "
                                + predicates(config["folds"][fold])["outer"]).fetchdf()
            identical_members(receipt["outer"], members(truth))
            checks[fold], recalculated[fold] = {"fits": fit_audit, "calibration": calibration}, {}
            truth_dicts = truth.to_dict("records")
            for strategy in SCHEMES:
                name = f"{strategy}.csv.gz"
                path = folder / name
                digest = sha256_file(path)
                if digest != receipt["files"][name]:
                    raise ValueError(f"Prediction hash mismatch: {path}")
                if strategy == SCHEMES[0]:
                    baseline = ROOT / manifest["baseline_source"]
                    if digest != sha256_file(baseline) or digest != read_json(baseline.parent / "manifest.json")["artifacts"][baseline.name]:
                        raise ValueError("Baseline bytes differ from original frozen artifact")
                pred = pd.read_csv(path, dtype={"pkg_no": str}, float_precision="round_trip", keep_default_na=False)
                if list(pred.columns) != ["pkg_no", "pred_hours"]:
                    raise ValueError("Invalid prediction columns")
                on_disk = truth[["pkg_no", "elapsed_hours"]].merge(pred, on="pkg_no", validate="one_to_one")
                if len(on_disk) != len(truth) or (on_disk.pred_hours < on_disk.elapsed_hours + 1e-6).any():
                    raise ValueError("Invalid prediction ID or elapsed floor")
                score = evaluate(truth_dicts, pred.to_dict("records"))
                if set(score["groups"]) != PROVIDERS:
                    raise ValueError("Missing provider coverage")
                stored = recorded[fold][strategy]
                difference = max(abs(score[key] - stored[key]) for key in ("A", "B", "ME", "pen_ontime", "pen_severe"))
                if difference > 1e-8 or score["groups"] != stored["groups"]:
                    raise ValueError("Official independent score differs")
                recalculated[fold][strategy] = score
                checks[fold][strategy] = dict(**members(pred), prediction_sha256=digest,
                                              max_score_error=difference, all_eight_providers=True)
    decision = compare(recalculated, registered_config["gates"], registered_config["tie_order"])
    if decision["selected"] != read_json(directory / "evaluation/decision.json")["selected"]:
        raise ValueError("Independent selection disagrees")
    return dict(status="passed", checks=checks, selection=decision["selected"],
                metrics_sha256=sha256_file(directory / "evaluation/metrics.json"),
                decision_sha256=sha256_file(directory / "evaluation/decision.json"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id")
    args = parser.parse_args()
    if Path(args.run_id).name != args.run_id or args.run_id in (".", ".."):
        raise ValueError("Invalid run ID")
    run = ROOT / "runs" / args.run_id
    result = verify(run)
    dump(run / "evaluation/independent_verification.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
