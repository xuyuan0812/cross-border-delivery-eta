"""Reproduce the final V3 CSV from immutable model and calibration artifacts."""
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
from f4.splits import summarize
from scripts.freeze_v3_submission import EXPECTED_TEST, TEST_CUTOFF, final_predictions, new_channel_mask
from scripts.run_v3_migration import (
    SELECTION, VARIANTS, load_calibration, load_features, local_run, predict, raw_target, restore_model,
)
from scripts.run_v3_replacement import historical_blocks, members, read_json, sql_time
from scripts.submission_freeze import validate_csv


def verify(directory):
    manifest = read_json(directory / "manifest.json")
    if (manifest["status"] != "predictions_ready_for_audit" or manifest["strategy"] != SELECTION
            or manifest["training_variant"] not in VARIANTS or manifest["uploaded"]
            or pd.Timestamp(manifest["cutoff"]) != TEST_CUTOFF):
        raise ValueError("Unexpected frozen final V3 manifest")
    for filename, expected in manifest["fingerprints"].items():
        if sha256_file(directory / "snapshot" / filename) != expected or sha256_file(ROOT / filename) != expected:
            raise ValueError(f"Frozen code or table format has changed: {filename}")
    cache = directory / "strict_e2.duckdb"
    calibration_file = directory / "calibration.json"
    if sha256_file(cache) != manifest["cache_sha256"] or sha256_file(calibration_file) != manifest["calibration_sha256"]:
        raise ValueError("Cache or calibration receipt differs")
    config = manifest["config"]
    cutoff = TEST_CUTOFF
    blocks = historical_blocks(cutoff, config["calibration_days_before_cutoff"])
    mode = manifest["training_variant"]
    with open_cache(ROOT / "cache/data.duckdb", verify_sources=True) as con:
        source = json.loads(con.execute("SELECT document FROM metadata").fetchone()[0])["sources"]
        if source != manifest["data"]:
            raise ValueError("Reproduction source differs")
        target_fit = summarize(con, manifest["fit"]["predicate"])
        if dict(n=target_fit["count"], id_sha256=target_fit["id_sha256"]) != {
                key: manifest["fit"][key] for key in ("n", "id_sha256")}:
            raise ValueError("Final fitted member set differs")
        condition = f"pay_time >= {sql_time(cutoff)}"
        if mode == "known":
            condition += f" OR sign_time >= {sql_time(cutoff)} OR issue_time >= {sql_time(blocks[-1][1])}"
        if con.execute(f"SELECT count(*) FROM train WHERE ({manifest['fit']['predicate']}) AND ({condition})").fetchone()[0]:
            raise ValueError("Final model violated its time boundary")
        if len(manifest["history"]) != len(blocks):
            raise ValueError("Incomplete historical prediction inventory")
        for index, (item, (start, end)) in enumerate(zip(manifest["history"], blocks), 1):
            fit = item["fit"]
            fit_count = summarize(con, fit["predicate"])
            if fit_count["count"] != fit["n"] or fit_count["id_sha256"] != fit["id_sha256"]:
                raise ValueError("Historical model membership mismatch")
            future = con.execute(f"""SELECT count(*) FROM train WHERE ({fit['predicate']})
                AND (sign_time >= {sql_time(start)} OR issue_time >= {sql_time(start)} OR pay_time >= {sql_time(start)})""").fetchone()[0]
            if future:
                raise ValueError("Historical models used unavailable labels")
            file = directory / f"block{index}_predictions.npz"
            if sha256_file(file) != item["prediction_sha256"]:
                raise ValueError("Historical prediction bytes differ")
            with np.load(file, allow_pickle=False) as history:
                if members(pd.DataFrame({"pkg_no": history["pkg_no"]})) != {
                        name: item["target"][name] for name in ("n", "id_sha256")}:
                    raise ValueError("Out-of-fold IDs differ")
            target = summarize(con, item["target"]["predicate"])
            if target["count"] != item["target"]["n"] or target["id_sha256"] != item["target"]["id_sha256"]:
                raise ValueError("Out-of-fold query does not reproduce")
            invalid = con.execute(f"""SELECT count(*) FROM train WHERE ({item['target']['predicate']})
                AND (issue_time < {sql_time(start)} OR issue_time >= {sql_time(end)} OR ({fit['predicate']}))""").fetchone()[0]
            if invalid:
                raise ValueError("Overlapping fit or wrong historical prediction time")
        features = load_features("test", "TRUE", config, cache, cutoff).sort_values("pkg_no", ascending=False)
        rows = raw_target(con, "test", "TRUE", features)
    csv = directory / "submission.csv"
    checked = validate_csv(csv, rows[["pkg_no", "elapsed_hours"]])
    if len(rows) != EXPECTED_TEST or checked != manifest["receipt"]:
        raise ValueError("Official CSV receipt mismatch")
    model, meta = restore_model(directory / manifest["model_dir"], config)
    if meta != manifest["fit"]:
        raise ValueError("Saved model manifest differs")
    calibration = load_calibration(read_json(calibration_file))
    amounts = final_predictions(calibration, predict(model, features, meta), rows, manifest["route"])
    written = pd.read_csv(csv, dtype={"pkg_no": str}, float_precision="round_trip")
    joined = rows.merge(written, on="pkg_no", validate="one_to_one")
    np.testing.assert_allclose(joined.pred_hours.to_numpy(), amounts, atol=1e-8, rtol=0)
    new_count = int(new_channel_mask(rows).sum())
    if new_count != manifest["route"]["physically_matched"]:
        raise ValueError("New-channel scope differs")
    groups = [{"provider": name, "n": len(part), "mean_promise_hours": float(part.pred_hours.mean())}
              for name, part in joined.groupby("lgs_company_nm", sort=True)]
    return dict(status="passed", receipt=checked, source=source, new_channel_n=new_count, groups=groups,
                max_saved_model_error=float(np.max(np.abs(joined.pred_hours.to_numpy() - amounts))),
                equal_to_saved_model=True, independently_checked_historical_clock=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id")
    args = parser.parse_args()
    directory = local_run(args.run_id)
    result = verify(directory)
    dump(directory / "csv_independent_verification.json", result)
    print(f"Reproduced {result['receipt']['n']:,} official CSV predictions from the saved V3 model")


if __name__ == "__main__":
    main()
