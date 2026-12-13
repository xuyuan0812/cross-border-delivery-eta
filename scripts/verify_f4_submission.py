"""Audit the frozen CSV using the source test IDs and the saved B0 model and rule."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from f4.data import dump, open_cache, sha256_file
from f4.models import FixedQuantiles
from f4.research5 import OffsetRule
from f4.splits import summarize
from scripts.check_b0_migration import COLUMNS, ROUTE, RULE, infer_b0, make_rules, raw_model
from scripts.freeze_b0_submission import local_run
from scripts.run_v3_replacement import read_json
from scripts.submission_freeze import validate_csv


def verify(directory):
    manifest = read_json(directory / "manifest.json")
    if (manifest["status"] != "ready_for_user_review" or manifest["strategy"] != "C_old_tail"
            or manifest["uploaded"]):
        raise ValueError("Unexpected submission state")
    for filename, expected in manifest["fingerprints"].items():
        if sha256_file(directory / "snapshot" / filename) != expected:
            raise ValueError(f"Frozen implementation differs: {filename}")
    path = directory / "submission.csv"
    model = FixedQuantiles.load(directory / "target_model.json")
    rule = OffsetRule.load(directory / "rule.json")
    with open_cache(ROOT / "cache/data.duckdb", verify_sources=True) as con:
        source = json.loads(con.execute("SELECT document FROM metadata").fetchone()[0])["sources"]
        if source != manifest["data"]:
            raise ValueError("Submission data fingerprint differs")
        fit = summarize(con, manifest["fit"]["predicate"])
        if fit["count"] != manifest["fit"]["n"] or fit["id_sha256"] != manifest["fit"]["id_sha256"]:
            raise ValueError("Final model training member mismatch")
        clock, config = pd.Timestamp(manifest["cutoff"]), read_json(RULE)["config"]
        rebuilt, rebuilt_fit = raw_model(con, clock, config,
                                        known=manifest["training_variant"] == "known")
        if rebuilt_fit != manifest["fit"] or rebuilt.groups != model.groups or rebuilt.global_value != model.global_value:
            raise ValueError("Saved model differs from independent recomputation on exact training members")
        with TemporaryDirectory() as temporary:
            recalibrated = make_rules(con, clock, config, Path(temporary),
                                      known=manifest["training_variant"] != "full_refit")
        if (recalibrated.offsets != rule.offsets or recalibrated.fallback != rule.fallback
                or recalibrated.epsilon != rule.epsilon):
            raise ValueError("Saved calibration differs from fresh data and registered rule")
        rows = con.execute(f"SELECT {COLUMNS},shpp_chnl,COALESCE(({ROUTE}),FALSE) AS physical_route "
                           "FROM test ORDER BY pkg_no DESC").fetchdf()
    checked = validate_csv(path, rows[["pkg_no", "elapsed_hours"]])
    if len(rows) != 911415 or checked != manifest["receipt"]:
        raise ValueError("CSV write receipt mismatch")
    expected = infer_b0(model, rule, rows)
    channel = rows.lgs_company_nm.eq("LSP_0001") & rows.shpp_chnl.isin(["CH_0053", "CH_0051"])
    matching = channel & rows.physical_route
    route = manifest["route"]
    if int(channel.sum()) != route["n"] or int(matching.sum()) != route["physical_match"]:
        raise ValueError("New channels differ from frozen scope")
    if route["adopted"]:
        expected[matching] = np.maximum(expected[matching], route["floor"])
    written = pd.read_csv(path, dtype={"pkg_no": str}, float_precision="round_trip")
    joined = rows.merge(written, on="pkg_no", validate="one_to_one")
    np.testing.assert_array_equal(joined.pred_hours.to_numpy(), expected)
    groups = [{"provider": group, "n": len(part), "mean_promise_hours": float(part.pred_hours.mean()),
               "min_elapsed_margin_hours": float((part.pred_hours - part.elapsed_hours).min())}
              for group, part in joined.groupby("lgs_company_nm", sort=True)]
    return dict(status="passed", receipt=checked, groups=groups, new_channel_n=int(channel.sum()),
                equal_to_saved_model=True, equal_to_recomputed_fit=True,
                equal_to_recomputed_calibration=True, source=source)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id")
    args = parser.parse_args()
    directory = local_run(args.run_id)
    result = verify(directory)
    dump(directory / "csv_independent_verification.json", result)
    print(f"Verified {result['receipt']['n']:,} rows against the source and restored model")


if __name__ == "__main__":
    main()
