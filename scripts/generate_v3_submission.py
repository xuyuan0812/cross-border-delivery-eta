"""Generate final V3 competition submission (reports/v2/v3/submission_v3.csv) + full audit.

Pipeline (1:1 mirror of validated Track F V3):
  1. Loads full train (pay_time < 2026-09-21, excluding 2026-08-31 ETL artifact) and full test (911,415 rows).
  2. Builds strict 14-day forward-causal OOF predictions over [2026-09-07, 2026-09-21) using
     DecoupledQuantileModel (BT_0001 vs BT_0002, linear+log1p blend, mild inverse-share gamma=0.30,
     6-knot V3 conditional CDF).
  3. Fits LagrangianCDFCalibrator (2-multiplier exact parcel-level KKT + Stochastic Drift Expected-Score
     calibration using strictly-causal drift vol < 2026-09-21 and time-decayed 14d OOF weights).
  4. Refits final full-data DecoupledQuantileModel on ALL train < 2026-09-21 and predicts test.
  5. Applies LSP_0001 Dual-Cohort Protection on test:
       - Old 3P CH_0228 (44.25%): keeps LSP_0001's own calibrated offset.
       - New Platform Air CH_0053/CH_0051 (55.75%): scored by BT_0002 model (zero old 3P tree pollution),
         and uses physical-route (WH_0005|MC_0003|OT_0002|EA_0002) recent OOF calibration residual +
         launch safety buffer (--lsp1-launch-buffer, default +15h; costs only +0.19h global ME).
  6. Validates submission format (exact 911,415 rows, exact pkg_no match, finite > elapsed > 0) and
     writes a full 8-provider & special-subpopulation audit report.

Usage:
    # Full production run (recommended on compute machine):
    python -u scripts/generate_v3_submission.py --tier E2 --drift-scale 0.80

    # Fast end-to-end dry-run check (1/50 train sample, 20 trees):
    python -u scripts/generate_v3_submission.py --dry-run-sample 50 --max-rounds 20
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Dict

import duckdb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from f4.v2.calibration import (
    LagrangianCDFCalibrator,
    StochasticDriftCalibrator,
    evaluate_predictions,
)
from f4.v2.features import RAW_DB, V2_DIR, ensure_feature_cache, fetch_dataset
from f4.v2.models import (
    DecoupledQuantileModel,
    V3_QUANTILE_ALPHAS,
    compute_time_decay_weights,
)


CUTOFF_C = "2026-09-21 00:00:00"
LSP1_NEW_CHANNELS = ("CH_0053", "CH_0051")
LSP1_NEW_ROUTE = "WH_0005|MC_0003|OT_0002|EA_0002"


def _estimate_causal_drift_vol(cutoff_c: str = CUTOFF_C, prior_vol: float = 18.0) -> Dict[str, float]:
    con = duckdb.connect(str(RAW_DB), read_only=True)
    try:
        q = f"""
        WITH blk AS (
            SELECT lgs_company_nm AS lsp,
                   FLOOR((CAST(pay_time AS DATE) - DATE '2026-08-01') / 5) AS b,
                   QUANTILE_CONT(y_total_hours, 0.97) AS p97
            FROM train
            WHERE pay_time >= TIMESTAMP '2026-08-01' AND pay_time < TIMESTAMP '{cutoff_c}'
              AND CAST(pay_time AS DATE) != DATE '2026-08-31'
            GROUP BY 1, 2 HAVING COUNT(*) >= 100
        ),
        diffs AS (
            SELECT lsp, p97 - LAG(p97) OVER (PARTITION BY lsp ORDER BY b) AS d_p97 FROM blk
        )
        SELECT lsp, COUNT(d_p97) AS n_diff, STDDEV(d_p97) AS std_d
        FROM diffs WHERE d_p97 IS NOT NULL GROUP BY 1
        """
        df = con.execute(q).df()
    finally:
        con.close()

    out: Dict[str, float] = {}
    for _, row in df.iterrows():
        n_d = float(row["n_diff"])
        sd = float(row["std_d"]) if pd.notna(row["std_d"]) else prior_vol
        vol = (n_d * sd + 3.0 * prior_vol) / (n_d + 3.0)
        out[str(row["lsp"])] = round(float(np.clip(vol, 12.0, 40.0)), 2)
    return out


def _validate_submission(sub_df: pd.DataFrame, df_te: pd.DataFrame) -> Dict:
    expected_n = len(df_te)
    assert len(sub_df) == expected_n, f"Row count mismatch: {len(sub_df)} != {expected_n}"
    assert list(sub_df.columns) == ["pkg_no", "pred_hours"], f"Bad columns: {list(sub_df.columns)}"
    assert sub_df["pkg_no"].nunique() == expected_n, "Duplicate pkg_no detected"
    assert (sub_df["pkg_no"].to_numpy() == df_te["pkg_no"].to_numpy()).all(), "pkg_no order/set mismatch"
    preds = sub_df["pred_hours"].to_numpy(dtype=np.float64)
    elap = df_te["elapsed_hours"].to_numpy(dtype=np.float64)
    assert np.isfinite(preds).all(), "Non-finite pred_hours detected"
    assert (preds > 0).all(), "Non-positive pred_hours detected"
    assert (preds > elap).all(), "Found pred_hours <= elapsed_hours"
    return {
        "n_rows": int(expected_n),
        "pred_min": round(float(preds.min()), 3),
        "pred_p50": round(float(np.median(preds)), 3),
        "pred_mean": round(float(preds.mean()), 3),
        "pred_p90": round(float(np.quantile(preds, 0.90)), 3),
        "pred_p97": round(float(np.quantile(preds, 0.97)), 3),
        "pred_max": round(float(preds.max()), 3),
        "all_gt_elapsed": True,
        "all_finite_positive": True,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", type=str, default="E2", choices=["E2", "E3", "E4"])
    ap.add_argument("--target-transform", type=str, default="blend", choices=["linear", "log1p", "blend"])
    ap.add_argument("--provider-gamma", type=float, default=0.30)
    ap.add_argument("--drift-scale", type=float, default=0.80)
    ap.add_argument("--half-life", type=float, default=None, help="Training decay half-life (None=equal weight)")
    ap.add_argument("--cal-half-life", type=float, default=10.0)
    ap.add_argument("--lsp1-launch-buffer", type=float, default=15.0, help="Extra safety hours for new CH_0053/0051")
    ap.add_argument("--max-rounds", type=int, default=450)
    ap.add_argument("--dry-run-sample", type=int, default=1, help="1=full production run, >1=fast dry-run sample")
    ap.add_argument("--out-dir", type=str, default=str(V2_DIR / "v3"))
    args = ap.parse_args()

    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ensure_feature_cache(force_rebuild=False)

    feat_tier_sql = "E3" if args.tier == "E4" else args.tier
    samp_sql = f" AND (hash(pkg_no) % {args.dry_run_sample} = 0)" if args.dry_run_sample > 1 else ""
    c_ts = pd.Timestamp(CUTOFF_C)
    w1_start = (c_ts - pd.Timedelta(days=14)).strftime("%Y-%m-%d %H:%M:%S")
    w2_start = (c_ts - pd.Timedelta(days=7)).strftime("%Y-%m-%d %H:%M:%S")

    drift_vol = _estimate_causal_drift_vol(CUTOFF_C)
    print(f"[V3 Submission] tier={args.tier}, xf={args.target_transform}, drift_scale={args.drift_scale}, dry_mod={args.dry_run_sample}")
    print(f"  causal_drift_vol={drift_vol}")

    tr_where = f"pay_time < TIMESTAMP '{CUTOFF_C}' AND CAST(pay_time AS DATE) != DATE '2026-08-31'{samp_sql}"
    te_where = "1=1" if args.dry_run_sample == 1 else f"(hash(pkg_no) % {args.dry_run_sample} = 0)"

    df_tr = fetch_dataset("train", tr_where, track="F", feature_tier=feat_tier_sql, fixed_asof=None, smooth_mode="stratified")
    df_te = fetch_dataset("test", te_where, track="F", feature_tier=feat_tier_sql, fixed_asof=CUTOFF_C, include_target=False, smooth_mode="stratified")
    print(f"  Loaded train={len(df_tr):,}, test={len(df_te):,} ({time.time()-t0:.1f}s)")

    # 1. Build 14-day forward-causal OOF over [2026-09-07, 2026-09-21)
    pay_all = pd.to_datetime(df_tr["pay_time"])
    t_w1, t_w2 = pd.Timestamp(w1_start), pd.Timestamp(w2_start)
    df_cal = df_tr.loc[pay_all >= t_w1].copy()
    m_w1 = (pd.to_datetime(df_cal["pay_time"]) < t_w2).to_numpy()

    print(f"  Fitting 14d OOF models (cal={len(df_cal):,}) ...")
    m0 = DecoupledQuantileModel(feat_tier_sql, V3_QUANTILE_ALPHAS, args.target_transform, args.provider_gamma, args.max_rounds).fit(
        df_tr.loc[pay_all < t_w1], "pay_time", w1_start, args.half_life
    )
    p0 = m0.predict(df_cal.loc[m_w1])

    m1 = DecoupledQuantileModel(feat_tier_sql, V3_QUANTILE_ALPHAS, args.target_transform, args.provider_gamma, args.max_rounds).fit(
        df_tr.loc[pay_all < t_w2], "pay_time", w2_start, args.half_life
    )
    p1 = m1.predict(df_cal.loc[~m_w1])

    base_cal = np.empty(len(df_cal), dtype=np.float64)
    cdf_cal = np.empty((len(df_cal), len(V3_QUANTILE_ALPHAS)), dtype=np.float64)
    base_cal[m_w1], base_cal[~m_w1] = p0["base_total"], p1["base_total"]
    cdf_cal[m_w1], cdf_cal[~m_w1] = p0["cdf_total"], p1["cdf_total"]
    cdf_alphas = p0["cdf_alphas"]

    refit_rounds = {
        bt: {a: max(20, int(round(1.05 * m1.best_iters[bt][a]))) for a in V3_QUANTILE_ALPHAS}
        for bt in m1.best_iters
    }
    del m0, m1
    gc.collect()

    # 2. Fit LagrangianCDFCalibrator on 14d OOF using TRUE test provider shares!
    g_cal = df_cal["lgs_company_nm"].to_numpy(dtype=str)
    y_cal = df_cal["y_total_hours"].to_numpy(dtype=np.float64)
    e_cal = df_cal["elapsed_hours"].to_numpy(dtype=np.float64)
    w_cal = compute_time_decay_weights(df_cal["pay_time"], ref_time=CUTOFF_C, half_life_days=args.cal_half_life)

    g_te = df_te["lgs_company_nm"].to_numpy(dtype=str)
    e_te = df_te["elapsed_hours"].to_numpy(dtype=np.float64)
    uniq_g, cnt_g = np.unique(g_te, return_counts=True)
    shares_te = {str(k): float(c) / float(len(g_te)) for k, c in zip(uniq_g, cnt_g)}

    cal_lag = LagrangianCDFCalibrator(
        provider_shares=shares_te,
        drift_scale=args.drift_scale,
        drift_vol_map=drift_vol,
    ).fit(g_cal, y_cal, base_cal, cdf_alphas, cdf_cal, e_cal, sample_weight=w_cal)

    # Compute OOF calibration residual specifically for LSP_0001's new physical route WH_0005|MC_0003|OT_0002|EA_0002
    rt_mask_cal = (df_cal["route_key"] == LSP1_NEW_ROUTE).to_numpy()
    if int(rt_mask_cal.sum()) >= 200:
        rt_cal = StochasticDriftCalibrator(
            provider_shares={"RT": shares_te.get("LSP_0001", 0.0223)},
            drift_scale=args.drift_scale,
            drift_vol_map={"RT": drift_vol.get("LSP_0001", 21.6)},
        ).fit(
            np.full(int(rt_mask_cal.sum()), "RT", dtype="<U2"),
            y_cal[rt_mask_cal],
            base_cal[rt_mask_cal],
            e_cal[rt_mask_cal],
            sample_weight=w_cal[rt_mask_cal],
        )
        route_offset = float(rt_cal.offsets["RT"])
    else:
        route_offset = float(cal_lag.offsets.get("LSP_0006", 10.0))

    lsp1_new_offset = route_offset + float(args.lsp1_launch_buffer)
    print(f"  Lagrangian multipliers: { {k: v for k, v in cal_lag.multipliers.items() if v} }")
    print(f"  Provider offsets: { {k: round(v, 2) for k, v in cal_lag.offsets.items()} }")
    print(f"  LSP_0001 Dual-Cohort Protection: old CH_0228 offset={cal_lag.offsets.get('LSP_0001', 0.0):.2f}h | new CH_0053/0051 route_off={route_offset:.2f}h + launch_buf={args.lsp1_launch_buffer:.1f}h => {lsp1_new_offset:.2f}h")

    oof_m = evaluate_predictions(g_cal, y_cal, cal_lag.predict(g_cal, base_cal, cdf_alphas, cdf_cal, e_cal))
    print(f"  14d OOF calibration score: A={oof_m['A']:.2f} (ME={oof_m['ME']:.2f}, on={oof_m['pen_ontime']:.2f}, sev={oof_m['pen_severe']:.2f})")

    del df_cal
    gc.collect()

    # 3. Refit final full-data DecoupledQuantileModel on ALL train < 2026-09-21 and predict test
    print(f"  Refitting final full-data DecoupledQuantileModel (rounds={refit_rounds}) ...")
    m_full = DecoupledQuantileModel(feat_tier_sql, V3_QUANTILE_ALPHAS, args.target_transform, args.provider_gamma, args.max_rounds).fit(
        df_tr, "pay_time", CUTOFF_C, args.half_life, fixed_rounds_by_bt=refit_rounds
    )
    pred_te = m_full.predict(df_te)
    del m_full, df_tr
    gc.collect()

    # Apply LSP_0001 Dual-Cohort offset override on test
    offs_te = np.array([cal_lag.offsets.get(str(k), cal_lag.fallback) for k in g_te], dtype=np.float64)
    is_lsp1_new = (df_te["lgs_company_nm"] == "LSP_0001").to_numpy() & df_te["shpp_chnl"].isin(LSP1_NEW_CHANNELS).to_numpy()
    offs_te[is_lsp1_new] = lsp1_new_offset

    final_preds = cal_lag.predict(
        g_te, pred_te["base_total"], pred_te["cdf_alphas"], pred_te["cdf_total"], e_te, override_offsets=offs_te
    )

    sub_df = pd.DataFrame({"pkg_no": df_te["pkg_no"].to_numpy(), "pred_hours": np.round(final_preds, 4)})
    val_summary = _validate_submission(sub_df, df_te)

    tag = "submission_v3_dryrun" if args.dry_run_sample > 1 else "submission_v3"
    csv_path = out_dir / f"{tag}.csv"
    sub_df.to_csv(csv_path, index=False)

    # 4. Build comprehensive 8-provider + special-subpopulation audit report
    df_te["pred_hours"] = final_preds
    df_te["pred_rem"] = final_preds - e_te
    prov_rows = []
    for k, sub in df_te.groupby("lgs_company_nm"):
        prov_rows.append({
            "lgs_company_nm": k,
            "n_test": int(len(sub)),
            "share_pct": round(100.0 * len(sub) / len(df_te), 2),
            "elap_mean": round(float(sub["elapsed_hours"].mean()), 2),
            "pred_p50": round(float(sub["pred_hours"].median()), 1),
            "pred_mean": round(float(sub["pred_hours"].mean()), 1),
            "pred_p90": round(float(sub["pred_hours"].quantile(0.90)), 1),
            "pred_p97": round(float(sub["pred_hours"].quantile(0.97)), 1),
        })
    prov_df = pd.DataFrame(prov_rows)

    specials = [
        ("LSP_0001 CH_0053 (new air)", (df_te["lgs_company_nm"] == "LSP_0001") & (df_te["shpp_chnl"] == "CH_0053")),
        ("LSP_0001 CH_0051 (unseen air)", (df_te["lgs_company_nm"] == "LSP_0001") & (df_te["shpp_chnl"] == "CH_0051")),
        ("LSP_0001 CH_0228 (old 3P)", (df_te["lgs_company_nm"] == "LSP_0001") & (df_te["shpp_chnl"] == "CH_0228")),
        ("LSP_0005 CH_0032 (unseen)", (df_te["lgs_company_nm"] == "LSP_0005") & (df_te["shpp_chnl"] == "CH_0032")),
        ("LSP_0006 CH_0218 (new US WH)", (df_te["lgs_company_nm"] == "LSP_0006") & (df_te["shpp_chnl"] == "CH_0218")),
        ("LSP_0007 EA_0001 (overload)", (df_te["lgs_company_nm"] == "LSP_0007") & (df_te["end_airport_cd"] == "EA_0001")),
        ("Test 09-25 Mid-Autumn 3P", (pd.to_datetime(df_te["pay_time"]).dt.strftime("%Y-%m-%d") == "2026-09-25") & (df_te["business_tp"] == "BT_0001")),
    ]
    spec_rows = []
    for nm, msk in specials:
        s = df_te.loc[msk]
        if len(s) == 0:
            continue
        spec_rows.append({
            "subpopulation": nm,
            "n": int(len(s)),
            "elap_mean": round(float(s["elapsed_hours"].mean()), 2),
            "pred_p50": round(float(s["pred_hours"].median()), 1),
            "pred_mean": round(float(s["pred_hours"].mean()), 1),
            "pred_p97": round(float(s["pred_hours"].quantile(0.97)), 1),
        })
    spec_df = pd.DataFrame(spec_rows)

    def _df_to_md(df: pd.DataFrame) -> str:
        cols = list(df.columns)
        lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
        for _, r in df.iterrows():
            lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
        return "\n".join(lines)

    audit_md = out_dir / f"{tag}_audit.md"
    audit_lines = [
        f"# V3 Submission Audit ({tag})",
        "",
        f"- **CSV**: `{csv_path.name}` ({val_summary['n_rows']:,} rows, all finite > elapsed > 0)",
        f"- **Config**: `tier={args.tier}`, `xf={args.target_transform}`, `gamma={args.provider_gamma}`, `drift_scale={args.drift_scale}`, `lsp1_launch_buffer={args.lsp1_launch_buffer}h`",
        f"- **Global pred summary**: min={val_summary['pred_min']}h, p50={val_summary['pred_p50']}h, mean={val_summary['pred_mean']}h, p90={val_summary['pred_p90']}h, p97={val_summary['pred_p97']}h, max={val_summary['pred_max']}h",
        f"- **14d OOF score**: A={oof_m['A']:.2f} (ME={oof_m['ME']:.2f}, on={oof_m['pen_ontime']:.2f}, sev={oof_m['pen_severe']:.2f})",
        f"- **Elapsed**: {time.time()-t0:.1f}s",
        "",
        "## 8-Provider Distribution",
        "",
        _df_to_md(prov_df),
        "",
        "## Special Subpopulations Check",
        "",
        _df_to_md(spec_df),
        "",
    ]
    audit_md.write_text("\n".join(audit_lines), encoding="utf-8")

    meta_json = out_dir / f"{tag}_meta.json"
    meta_json.write_text(
        json.dumps({
            "validation": val_summary,
            "oof_metrics": oof_m,
            "multipliers": {k: list(v) if v else None for k, v in cal_lag.multipliers.items()},
            "offsets": {k: round(float(v), 3) for k, v in cal_lag.offsets.items()},
            "lsp1_new_offset": round(lsp1_new_offset, 3),
            "providers": prov_rows,
            "specials": spec_rows,
        }, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\n[V3 Submission] Saved {csv_path} & {audit_md} in {time.time()-t0:.1f}s")
    print(prov_df.to_string(index=False))
    print("\nSpecial subpopulations:")
    print(spec_df.to_string(index=False))


if __name__ == "__main__":
    main()
