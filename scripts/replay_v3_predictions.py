"""Replay a deterministic sample of saved V3 predictions without reading outer labels."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from f4.data import dump, open_cache, sha256_file
from f4.models import load_booster
from f4.v2.calibration import AsymmetricJointCalibrator, LagrangianCDFCalibrator
from f4.v2.features import V2Encoder, fetch_dataset
from f4.v2.models import V3_QUANTILE_ALPHAS, predict_quantile_bundle
from scripts.run_v3_replacement import checked_prediction, fold_specs, members, read_json


def replay(folder):
    manifest = read_json(folder / "manifest.json")
    fold = manifest["fold"]
    if fold not in ("F1", "F2") or manifest["status"] != "predictions_ready" or manifest["smoke"]:
        raise ValueError("A frozen full development fold is required")
    fold_specs()
    for filename, digest in manifest["fingerprints"].items():
        if sha256_file(ROOT / filename) != digest:
            raise ValueError(f"Source differs from the trained runs: {filename}")
    receipt_path = folder / "prediction_receipt.json"
    receipt = read_json(receipt_path)
    if sha256_file(receipt_path) != manifest["receipt_sha256"]:
        raise ValueError("Receipt hash differs")
    condition = manifest["outer_predicate"]
    clock = manifest["fits"][-1]["cutoff"]
    with open_cache(ROOT / "cache/data.duckdb", verify_sources=True) as conn:
        source = conn.execute("SELECT pkg_no,elapsed_hours FROM train WHERE " + condition).fetchdf()
    if members(source) != receipt["outer"]:
        raise ValueError("Outer member mismatch")
    for filename, digest in receipt["files"].items():
        if sha256_file(folder / filename) != digest:
            raise ValueError(f"Saved forecast hash differs: {filename}")
        checked_prediction(folder / filename, source)
    if sha256_file(folder / "C_old_tail.csv.gz") != sha256_file(ROOT / manifest["baseline_source"]):
        raise ValueError("Reference differs from the original frozen prediction")
    features = fetch_dataset("train", f"({condition}) AND hash(pkg_no)%257=0", "S", "E2",
                             fixed_asof=clock, include_target=False, strict_cache=folder / "strict_e2.duckdb",
                             smooth_mode=manifest["config"]["smooth_mode"], threads=2)
    features = features.merge(source, on="pkg_no", validate="one_to_one", suffixes=("", "_original"))
    forecasts = {name: pd.read_csv(folder / f"{name}.csv.gz", float_precision="round_trip",
                                   dtype={"pkg_no": str}).set_index("pkg_no").pred_hours
                 for name in ("EXACT", "LAGRANG_V3")}
    checks = {}
    for business, subset in features.groupby("business_tp"):
        saved = read_json(folder / "target" / f"{business}_encoder.json")
        encoder = V2Encoder("E2")
        if encoder.feature_cols != saved["feature_cols"]:
            raise ValueError("Stored encoder feature order differs")
        encoder.vocab = saved["vocab"]
        matrix = encoder.transform(subset)
        matrix[saved["sparse"]] = np.nan
        model = {"__mode__": "blend"}
        for kind in ("lin", "log"):
            model[kind] = {}
            for alpha in V3_QUANTILE_ALPHAS:
                booster = load_booster(folder / "target" / f"{business}_{kind}_{alpha}.txt")
                booster.params["num_threads"] = 2
                model[kind][alpha] = booster
        prediction = predict_quantile_bundle(model, matrix, subset.elapsed_hours)
        for strategy, forecast in forecasts.items():
            settings = read_json(folder / f"{strategy}_calibration.json")
            if strategy == "EXACT":
                calibrator, extras = AsymmetricJointCalibrator(), ()
            else:
                calibrator = LagrangianCDFCalibrator(settings["target_shares"])
                calibrator.multipliers = settings["multipliers"]
                extras = prediction["cdf_alphas"], prediction["cdf_total"]
            calibrator.offsets = settings["offsets"]
            calibrator.fallback = settings["fallback"]
            amounts = calibrator.predict(subset.lgs_company_nm, prediction["base_total"], *extras,
                                         subset.elapsed_hours_original)
            original = forecast.loc[subset.pkg_no].to_numpy()
            np.testing.assert_allclose(amounts, original, atol=1e-8, rtol=0)
            checks[f"{business}/{strategy}"] = dict(n=len(subset), max_abs_error=float(np.abs(amounts - original).max()))
    return dict(status="passed", fold=fold, full_prediction_sets=3, members=receipt["outer"],
                restored_model_sample=checks, outer_labels_read=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--fold", choices=["F1", "F2"], required=True)
    args = parser.parse_args()
    if Path(args.run_id).name != args.run_id or args.run_id in (".", ".."):
        raise ValueError("Invalid run ID")
    folder = ROOT / "runs" / args.run_id / args.fold
    path = folder / "saved_model_replay.json"
    if path.exists():
        raise FileExistsError(path)
    result = replay(folder)
    dump(path, result)
    print(result)


if __name__ == "__main__":
    main()
