"""Generate the B0 fallback package only after verified selection and transfer."""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from f4.data import dump, open_cache, sha256_file
from f4.models import FixedQuantiles
from f4.research5 import OffsetRule
from scripts.check_b0_migration import COLUMNS, PROTOCOL, ROUTE, RULE, infer_b0, make_rules, pay_window, raw_model
from scripts.run_v3_replacement import now, read_json, sql_time
from scripts.submission_freeze import validate_csv, write_csv


def build(directory, replacement, migration):
    evaluation = replacement / "evaluation"
    selection = read_json(evaluation / "independent_verification.json")
    if (selection["status"] != "passed" or selection["selection"] != "C_old_tail"
            or selection["metrics_sha256"] != sha256_file(evaluation / "metrics.json")
            or selection["decision_sha256"] != sha256_file(evaluation / "decision.json")):
        raise ValueError("A verified decision to keep C_old_tail is required")
    decision = read_json(migration / "decision.json")
    migration_audit = read_json(migration / "independent_verification.json")
    if (migration_audit["status"] != "passed"
            or migration_audit["decision_sha256"] != sha256_file(migration / "decision.json")
            or migration_audit["selected"] != decision["selected"]
            or migration_audit["route_floor_passed"] != decision["route_floor_passed"]):
        raise ValueError("Independent migration evidence is required")
    version = decision["selected"]
    if version not in {"known", "full_old", "full_refit"}:
        raise ValueError("Unknown migration decision")
    registration = read_json(migration / "registration.json")
    if registration["code_sha256"] != sha256_file(ROOT / "scripts/check_b0_migration.py"):
        raise ValueError("Migration implementation has changed")
    if registration["protocol_sha256"] != sha256_file(PROTOCOL) or registration["frozen_sha256"] != sha256_file(RULE):
        raise ValueError("Migration protocol or fallback changed")
    cutoff = pd.Timestamp("2026-09-21")
    frozen = read_json(RULE)
    cfg = frozen["config"]
    directory.mkdir()
    dump(directory / "manifest.json", dict(status="running", started=now(), version=version))
    sources = [Path(__file__), ROOT / "scripts/check_b0_migration.py", ROOT / "scripts/submission_freeze.py",
               ROOT / "f4/models.py", ROOT / "f4/calibration.py", ROOT / "f4/research5.py", RULE, PROTOCOL,
               ROOT / "requirements.lock.txt", ROOT / "scripts/verify_b0_migration.py",
               ROOT / "scripts/verify_f4_submission.py", ROOT / "scripts/assemble_f4_report_evidence.py",
               ROOT / "scripts/render_f4_report.py"]
    fingerprints = {}
    for source in sources:
        relative = source.relative_to(ROOT)
        target = directory / "snapshot" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        fingerprints[str(relative)] = sha256_file(source)
    try:
        with open_cache(ROOT / "cache/data.duckdb", verify_sources=True) as con:
            metadata = json.loads(con.execute("SELECT document FROM metadata").fetchone()[0])
            if metadata["sources"] != read_json(migration / "sources.json"):
                raise ValueError("Source data differ from paired evidence")
            rows = con.execute(f"SELECT {COLUMNS}, shpp_chnl, ({ROUTE}) AS physical_route FROM test ORDER BY pkg_no").fetchdf()
            if len(rows) != 911415 or rows.pkg_no.duplicated().any() or not (rows.pay_time >= cutoff).all():
                raise ValueError("Official test membership is invalid")
            rule = make_rules(con, cutoff, cfg, directory, known=version != "full_refit")
            model, source_info = raw_model(con, cutoff, cfg, known=version == "known")
            model.save(directory / "target_model.json")
            restored = FixedQuantiles.load(directory / "target_model.json")
            restored_rule = OffsetRule.load(directory / "rule.json")
            predictions = infer_b0(model, rule, rows)
            np.testing.assert_array_equal(predictions, infer_b0(restored, restored_rule, rows))
            channel = (rows.lgs_company_nm == "LSP_0001") & rows.shpp_chnl.isin(["CH_0053", "CH_0051"])
            matching = channel & rows.physical_route.fillna(False)
            route_report = dict(n=int(channel.sum()), physical_match=int(matching.sum()), adopted=False)
            if decision["route_floor_passed"]:
                where = pay_window(cutoff - pd.Timedelta(days=14), cutoff)
                proxy = con.execute(f"SELECT y_total_hours FROM train WHERE ({where}) AND ({ROUTE}) "
                                    f"AND sign_time < {sql_time(cutoff)} AND lgs_company_nm <> 'LSP_0001'").fetchdf()
                route_report["supports"] = len(proxy)
                if len(proxy) >= 200:
                    proposed_floor = FixedQuantiles.value(proxy.y_total_hours) + 15
                    route_report.update(floor=proposed_floor, adopted=True)
                    predictions[matching] = np.maximum(predictions[matching], proposed_floor)
            dump(directory / "route_check.json", route_report)
            original = rows[["pkg_no", "elapsed_hours"]]
            path = directory / "submission.csv"
            receipt = write_csv(path, original, predictions)
            if validate_csv(path, original.iloc[::-1]) != receipt:
                raise ValueError("Independent reread disagrees with CSV receipt")
        dump(directory / "manifest.json", dict(status="ready_for_user_review", finalized=now(), cutoff=str(cutoff),
             strategy="C_old_tail", training_variant=version, fit=source_info, route=route_report,
             data=metadata["sources"], receipt=receipt, fingerprints=fingerprints,
             selection_sha256=sha256_file(replacement / "evaluation/independent_verification.json"),
             migration_sha256=sha256_file(migration / "decision.json"),
             migration_audit_sha256=sha256_file(migration / "independent_verification.json"), uploaded=False))
        print(json.dumps(receipt, indent=2))
    except BaseException as error:
        dump(directory / "manifest.json", dict(status="failed", finished=now(), version=version, error=str(error)))
        raise


def local_run(run_id):
    if not run_id or Path(run_id).name != run_id or run_id in (".", ".."):
        raise ValueError("Unsafe run ID")
    return ROOT / "runs" / run_id


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--replacement", required=True)
    parser.add_argument("--migration", required=True)
    args = parser.parse_args()
    build(local_run(args.run_id), local_run(args.replacement), local_run(args.migration))


if __name__ == "__main__":
    main()
