"""Offline payment-cohort transfer check for the accepted B0 fallback."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from f4.calibration import JointCalibrator, official_metrics
from f4.data import dump, open_cache, sha256_file
from f4.models import FixedQuantiles
from f4.research5 import OffsetRule, schedule, tail_rule
from f4.scoring import guard_fold
from f4.splits import load_config, predicates
from scripts.run_v3_replacement import compare, members, read_json, sql_time
from scripts.submission_freeze import validate_csv, write_csv

RULE = ROOT / "reports/research5/candidate_freeze.json"
PROTOCOL = ROOT / "docs/v3/13_全标签迁移与新渠道核验.md"
ROUTE = """business_tp='BT_0002' AND stk_cate_tp_nm='WH_0005' AND mode_category='MC_0003'
            AND operation_type='OT_0002' AND end_airport_cd='EA_0002'"""
COLUMNS = "pkg_no, pay_time, issue_time, lgs_company_nm, elapsed_hours"


def pay_window(start, end):
    return f"pay_time >= {sql_time(start)} AND pay_time < {sql_time(end)}"


def raw_model(con, clock, cfg, known):
    predicate = f"pay_time < {sql_time(clock)}"
    if known:
        predicate += f" AND issue_time < {sql_time(clock)} AND sign_time < {sql_time(clock)}"
    frame = con.execute(f"SELECT pkg_no,lgs_company_nm,y_total_hours FROM train WHERE {predicate}").fetchdf()
    if len(frame) < cfg["min_fit_count"]:
        raise ValueError("Insufficient model support")
    model = FixedQuantiles(cfg["model_min_provider_count"]).fit(frame.lgs_company_nm, frame.y_total_hours)
    return model, dict(members(frame), predicate=predicate)


def make_rules(con, cutoff, cfg, out, known):
    clock = cutoff - pd.Timedelta(days=16)
    q_where = pay_window(clock, cutoff - pd.Timedelta(days=14))
    if known:
        q_where += f" AND issue_time < {sql_time(cutoff)} AND sign_time < {sql_time(cutoff)}"
    q_rows = con.execute(f"SELECT {COLUMNS} FROM train WHERE {q_where} ORDER BY pkg_no").fetchdf()
    model, fit = raw_model(con, clock, cfg, known)
    model.save(out / "Q14_model.json")
    q_base = model.predict(q_rows.lgs_company_nm, q_rows.elapsed_hours)
    dump(out / "Q14_members.json", dict(members(q_rows), model=fit, predicate=q_where))
    write_csv(out / "Q14_raw.csv", q_rows, q_base)
    q_labels = con.execute(f"SELECT pkg_no,y_total_hours FROM train WHERE {q_where}").fetchdf()
    labels = q_rows[["pkg_no"]].merge(q_labels, on="pkg_no", validate="one_to_one")
    calibration = JointCalibrator(cfg["calibration"], cfg["epsilon"]).fit(
        q_rows.lgs_company_nm, labels.y_total_hours, q_base, q_rows.elapsed_hours)
    old = OffsetRule(calibration.offsets, calibration.fallback, cfg["epsilon"])
    old.save(out / "old_rule.json")
    known_clause = f" AND issue_time < {sql_time(cutoff)} AND sign_time < {sql_time(cutoff)}" if known else ""
    tail_parts, residual_bases, source = [], [], []
    for start, stop in schedule(cutoff, cfg)["blocks"]:
        where = pay_window(start, stop) + known_clause
        sub = con.execute(f"SELECT {COLUMNS} FROM train WHERE {where} ORDER BY pkg_no").fetchdf()
        model, member = raw_model(con, start, cfg, known)
        model.save(out / f"H_model_{start.date()}.json")
        base = model.predict(sub.lgs_company_nm, sub.elapsed_hours)
        write_csv(out / f"H_raw_{start.date()}.csv", sub, base)
        source.append(dict(members(sub), model=member, predicate=where))
        residual_bases.append(old.predict(sub.lgs_company_nm, base, sub.elapsed_hours))
        labels = con.execute(f"SELECT pkg_no,y_total_hours FROM train WHERE {where}").fetchdf()
        tail_parts.append(sub.merge(labels, on="pkg_no", validate="one_to_one"))
    tail_set = pd.concat(tail_parts, ignore_index=True)
    tail = tail_rule(tail_set, tail_set.y_total_hours, np.concatenate(residual_bases), cfg["tail"])
    group = tail["provider"]
    offsets = dict(old.offsets)
    offsets[group] = offsets.get(group, old.fallback) + tail["amount"]
    rule = OffsetRule(offsets, old.fallback, cfg["epsilon"])
    rule.save(out / "rule.json")
    dump(out / "calibration.json", dict(search=calibration.diagnostics, tail=tail, blocks=source))
    return rule


def infer_b0(model, rule, rows):
    base = model.predict(rows.lgs_company_nm, rows.elapsed_hours)
    return rule.predict(rows.lgs_company_nm, base, rows.elapsed_hours)


def evaluate_pair(results):
    aliases = {"known": "C_old_tail", "full_old": "EXACT", "full_refit": "LAGRANG_V3"}
    translated = {fold: {aliases[name]: score for name, score in row.items()} for fold, row in results.items()}
    inverse = {value: key for key, value in aliases.items()}
    decision = compare(translated, read_json(ROOT / "config/v3_replacement.json")["gates"])
    decision["selected"] = inverse[decision["selected"]]
    decision["comparison"] = {inverse[name]: result for name, result in decision["comparison"].items()}
    decision["evidence"] = "P1/P2 paid cohorts; paired offline-label sensitivity of B0"
    return decision


def route_proxy(con, cutoff, where, target, predictions, directory, name):
    route_ids = con.execute(f"SELECT pkg_no FROM train WHERE ({where}) AND ({ROUTE})").fetchdf().pkg_no
    sample = target.pkg_no.isin(route_ids).to_numpy()
    history_window = pay_window(cutoff - pd.Timedelta(days=14), cutoff)
    history = con.execute(f"SELECT lgs_company_nm,y_total_hours FROM train WHERE ({history_window}) "
                          f"AND ({ROUTE}) AND sign_time < {sql_time(cutoff)}").fetchdf()
    adjusted = predictions.copy()
    supports = {}
    for provider in sorted(target.loc[sample, "lgs_company_nm"].unique()):
        reference = history.loc[history.lgs_company_nm != provider, "y_total_hours"]
        supports[provider] = int(len(reference))
        if len(reference) >= 200:
            mask = sample & (target.lgs_company_nm == provider).to_numpy()
            adjusted[mask] = np.maximum(adjusted[mask], FixedQuantiles.value(reference) + 15)
    path = directory / f"{name}_route_proxy.csv"
    write_csv(path, target, adjusted)
    return sample, supports


def read_values(path, target):
    validate_csv(path, target[["pkg_no", "elapsed_hours"]])
    values = pd.read_csv(path, dtype={"pkg_no": str}, float_precision="round_trip")
    return target[["pkg_no"]].merge(values, on="pkg_no", validate="one_to_one").pred_hours.to_numpy()


def run(directory):
    directory.mkdir()
    frozen = read_json(RULE)
    cfg = frozen["config"]
    dump(directory / "registration.json", dict(frozen_sha256=sha256_file(RULE), protocol_sha256=sha256_file(PROTOCOL),
         config_sha256=sha256_file(ROOT / "config/v3_replacement.json"), code_sha256=sha256_file(__file__)))
    results, proxy_results = {}, {}
    with open_cache(ROOT / "cache/data.duckdb", verify_sources=True) as con:
        source = json.loads(con.execute("SELECT document FROM metadata").fetchone()[0])["sources"]
        dump(directory / "sources.json", source)
        experiment = load_config()
        stages = {}
        for fold in ("F1", "F2"):
            guard_fold(fold, experiment)
            spec = experiment["folds"][fold]
            cutoff = pd.Timestamp(spec["C"])
            where = predicates(spec)["pay_outer"]
            folder = directory / fold
            folder.mkdir()
            target = con.execute(f"SELECT {COLUMNS} FROM train WHERE {where} ORDER BY pkg_no").fetchdf()
            rules, models = {}, {}
            for mode in ("known", "full"):
                sub = folder / mode
                sub.mkdir()
                rules[mode] = make_rules(con, cutoff, cfg, sub, known=mode == "known")
                model, meta = raw_model(con, cutoff, cfg, known=mode == "known")
                model.save(sub / "target_model.json")
                dump(sub / "target_fit.json", meta)
                models[mode] = model
            predictions = {
                "known": infer_b0(models["known"], rules["known"], target),
                "full_old": infer_b0(models["full"], rules["known"], target),
                "full_refit": infer_b0(models["full"], rules["full"], target),
            }
            receipts, proxies = {}, {}
            for name, values in predictions.items():
                receipts[name] = write_csv(folder / f"{name}.csv", target, values)
                proxies[name] = route_proxy(con, cutoff, where, target, values, folder, name)
                receipts[name + "_route_proxy"] = validate_csv(folder / f"{name}_route_proxy.csv", target)
            dump(folder / "receipt.json", receipts)
            stages[fold] = (folder, where, proxies)
            print(fold, "paired prediction files sealed", len(target), flush=True)
        for fold, (folder, where, proxies) in stages.items():
            truth = con.execute(f"SELECT {COLUMNS},y_total_hours FROM train WHERE {where} ORDER BY pkg_no").fetchdf()
            results[fold], proxy_results[fold] = {}, {}
            for name, (mask, supports) in proxies.items():
                original, proxy = (read_values(folder / f"{key}.csv", truth) for key in (name, name + "_route_proxy"))
                results[fold][name] = official_metrics(truth.lgs_company_nm, truth.y_total_hours, original)
                alterations = official_metrics(truth.lgs_company_nm, truth.y_total_hours, proxy)
                proxy_results[fold][name] = dict(n=int(mask.sum()), supports=supports,
                    before_ontime=float((truth.y_total_hours[mask] <= original[mask]).mean()),
                    after_ontime=float((truth.y_total_hours[mask] <= proxy[mask]).mean()),
                    before_severe=float((truth.y_total_hours[mask] - original[mask] > 24).mean()),
                    after_severe=float((truth.y_total_hours[mask] - proxy[mask] > 24).mean()),
                    delta_a=alterations["A"] - results[fold][name]["A"])
    decision = evaluate_pair(results)
    chosen = [proxy_results[fold][decision["selected"]] for fold in ("F1", "F2")]
    decision["route_floor_passed"] = bool(
        all(item["after_ontime"] >= item["before_ontime"] and item["after_severe"] <= item["before_severe"]
            and item["delta_a"] <= 10 for item in chosen)
        and np.mean([item["before_severe"] - item["after_severe"] for item in chosen]) >= .01
        and np.mean([item["after_ontime"] for item in chosen]) >= .90
        and np.mean([item["after_severe"] for item in chosen]) <= .03
    )
    dump(directory / "metrics.json", results)
    dump(directory / "route_proxy_metrics.json", proxy_results)
    dump(directory / "decision.json", decision)
    print("B0 migration choice:", decision["selected"], "route floor:", decision["route_floor_passed"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id")
    args = parser.parse_args()
    if not args.run_id or Path(args.run_id).name != args.run_id or args.run_id in (".", ".."):
        raise ValueError("Unsafe run ID")
    run(ROOT / "runs" / args.run_id)


if __name__ == "__main__":
    main()
