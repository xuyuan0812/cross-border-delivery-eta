"""Recompute the B0 migration and route gates from the registered on-disk predictions."""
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
from f4.models import FixedQuantiles
from f4.scoring import evaluate, guard_fold
from f4.splits import load_config, predicates
from scripts.check_b0_migration import PROTOCOL, ROUTE, RULE, evaluate_pair, pay_window
from scripts.run_v3_replacement import FOLD_NAMES, PROVIDERS, members, read_json, sql_time
from scripts.submission_freeze import validate_csv

VARIANTS = ("known", "full_old", "full_refit")


def verify(run):
    registration = read_json(run / "registration.json")
    for key, path in (("protocol_sha256", PROTOCOL), ("frozen_sha256", RULE),
                      ("config_sha256", ROOT / "config/v3_replacement.json"),
                      ("code_sha256", ROOT / "scripts/check_b0_migration.py")):
        if sha256_file(path) != registration[key]:
            raise ValueError(f"Registration drift: {path}")
    experiment = load_config()
    split_manifest = read_json(ROOT / "reports/split_manifest.json")
    stored_metrics = read_json(run / "metrics.json")
    stored_proxy = read_json(run / "route_proxy_metrics.json")
    stored_decision = read_json(run / "decision.json")
    results, proxy_results, audit = {}, {}, {}
    with open_cache(ROOT / "cache/data.duckdb", verify_sources=True) as con:
        if json.loads(con.execute("SELECT document FROM metadata").fetchone()[0])["sources"] != read_json(run / "sources.json"):
            raise ValueError("Verified data differ from calibration source")
        for fold in FOLD_NAMES:
            guard_fold(fold, experiment)
            cutoff = pd.Timestamp(experiment["folds"][fold]["C"])
            where = predicates(experiment["folds"][fold])["pay_outer"]
            truth = con.execute(f"""SELECT pkg_no,lgs_company_nm,elapsed_hours,y_total_hours,
                COALESCE(({ROUTE}),FALSE) AS route FROM train WHERE {where}""").fetchdf()
            original = split_manifest["folds"][fold]["sets"]["pay_outer"]
            if members(truth) != dict(n=original["count"], id_sha256=original["id_sha256"]):
                raise ValueError("Payment cohort differs from registered members")
            history = con.execute(f"""SELECT lgs_company_nm,y_total_hours FROM train
                WHERE ({pay_window(cutoff - pd.Timedelta(days=14), cutoff)})
                AND ({ROUTE}) AND sign_time < {sql_time(cutoff)}""").fetchdf()
            route = truth.route.to_numpy(dtype=bool)
            thresholds, supports = {}, {}
            for provider in sorted(truth.loc[route, "lgs_company_nm"].unique()):
                source = history.loc[history.lgs_company_nm != provider, "y_total_hours"]
                supports[provider] = len(source)
                if len(source) >= 200:
                    thresholds[provider] = FixedQuantiles.value(source) + 15
            receipt = read_json(run / fold / "receipt.json")
            result, route_result, checks = {}, {}, {}
            source = truth[["pkg_no", "elapsed_hours"]]
            truth_records = truth.to_dict("records")
            for variant in VARIANTS:
                forecasts, scores = [], []
                for key in (variant, variant + "_route_proxy"):
                    path = run / fold / (key + ".csv")
                    actual = validate_csv(path, source)
                    if actual != receipt[key]:
                        raise ValueError(f"Prediction receipt differs: {path}")
                    forecasts_frame = pd.read_csv(path, dtype={"pkg_no": str}, float_precision="round_trip")
                    scores.append(evaluate(truth_records, forecasts_frame.to_dict("records")))
                    forecasts.append(source[["pkg_no"]].merge(forecasts_frame, on="pkg_no",
                                                              validate="one_to_one").pred_hours.to_numpy())
                    checks[key] = actual
                before, after = forecasts
                expected = before.copy()
                for provider, limit in thresholds.items():
                    mask = route & truth.lgs_company_nm.eq(provider).to_numpy()
                    expected[mask] = np.maximum(before[mask], limit)
                np.testing.assert_array_equal(after, expected)
                if set(scores[0]["groups"]) != PROVIDERS:
                    raise ValueError("Provider coverage differs")
                stored = stored_metrics[fold][variant]
                for key in ("A", "B", "ME", "pen_ontime", "pen_severe"):
                    if not np.isclose(scores[0][key], stored[key], atol=1e-8, rtol=0):
                        raise ValueError(f"Independent score differs: {fold} {variant} {key}")
                if scores[0]["groups"] != stored["groups"]:
                    raise ValueError(f"Independent group rates differ: {fold} {variant}")
                result[variant] = scores[0]
                actual_y = truth.y_total_hours.to_numpy()[route]
                proxy = dict(n=int(route.sum()), supports=supports,
                             before_ontime=float((actual_y <= before[route]).mean()),
                             after_ontime=float((actual_y <= after[route]).mean()),
                             before_severe=float((actual_y - before[route] > 24).mean()),
                             after_severe=float((actual_y - after[route] > 24).mean()),
                             delta_a=scores[1]["A"] - scores[0]["A"])
                for key, value in proxy.items():
                    expected_value = stored_proxy[fold][variant][key]
                    matches = np.isclose(value, expected_value, atol=1e-8, rtol=0) if isinstance(value, float) else value == expected_value
                    if not matches:
                        raise ValueError(f"Route proxy evidence differs: {fold} {variant} {key}")
                route_result[variant] = proxy
            results[fold], proxy_results[fold], audit[fold] = result, route_result, checks
    selected = evaluate_pair(results)["selected"]
    proxy = [proxy_results[fold][selected] for fold in FOLD_NAMES]
    route_passed = bool(all(
        row["after_ontime"] >= row["before_ontime"] and row["after_severe"] <= row["before_severe"] and row["delta_a"] <= 10
        for row in proxy
    ) and np.mean([row["before_severe"] - row["after_severe"] for row in proxy]) >= .01
        and np.mean([row["after_ontime"] for row in proxy]) >= .90
        and np.mean([row["after_severe"] for row in proxy]) <= .03)
    if selected != stored_decision["selected"] or route_passed != stored_decision["route_floor_passed"]:
        raise ValueError("Independent migration decision differs")
    return dict(status="passed", selected=selected, route_floor_passed=route_passed, checks=audit,
                decision_sha256=sha256_file(run / "decision.json"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id")
    args = parser.parse_args()
    if Path(args.run_id).name != args.run_id or args.run_id in (".", ".."):
        raise ValueError("Unsafe run ID")
    run = ROOT / "runs" / args.run_id
    result = verify(run)
    dump(run / "independent_verification.json", result)
    print("Twelve payment-cohort files and both decision gates independently verified")


if __name__ == "__main__":
    main()
