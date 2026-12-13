"""Run V3 first-principles experiments combining all 5 modeling & calibration upgrades:
  1. Multi-point 6-knot conditional CDF + Exact 2-multiplier parcel-level Lagrangian (LagrangianCDFCalibrator)
  2. Stochastic Drift Expected-Score Calibration (StochasticDriftCalibrator, strictly-causal drift vol < C)
  3. BT_0001 / BT_0002 physical decoupling + mild inverse-share provider weights (gamma=0.30)
  4. Quantile-equivariant log1p + linear ensemble (target_transform='blend') + asymmetric safe rec7 anchors
  5. Real-world holiday/typhoon drift quadrature awareness

Usage:
    python -u scripts/run_v3_experiments.py --tracks F --folds P1 P2 P3 --tiers E2 --sample-mod 4
    python -u scripts/run_v3_experiments.py --tracks S --folds F1 --tiers E2 --sample-mod 4
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import duckdb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from f4.v2.calibration import (
    AsymmetricJointCalibrator,
    LagrangianCDFCalibrator,
    SpreadAwareAsymmetricCalibrator,
    StochasticDriftCalibrator,
    compute_asymmetric_targets,
    evaluate_predictions,
)
from f4.v2.cleaning import TRACK_F_FOLDS, TRACK_S_FOLDS
from f4.v2.features import E2_NUM_COLS, RAW_DB, V2_DIR, ensure_feature_cache, fetch_dataset
from f4.v2.models import (
    DecoupledQuantileModel,
    V3_QUANTILE_ALPHAS,
    compute_time_decay_weights,
)


def _fmt(m: Dict) -> str:
    return f"A={m['A']:.2f} (ME={m['ME']:.2f}, on={m['pen_ontime']:.2f}, sev={m['pen_severe']:.2f}, B={m['B']:.2f})"


def _worst(m: Dict) -> str:
    issues = []
    for k, v in sorted(m["groups"].items()):
        p_on = 500.0 * max(0.0, 0.90 - v["ontime_rate"])
        p_sev = 500.0 * max(0.0, v["severe_rate"] - 0.03)
        if p_on > 0.01 or p_sev > 0.01:
            issues.append(f"{k}(on={v['ontime_rate']*100:.1f}%,sev={v['severe_rate']*100:.2f}%,pen={p_on+p_sev:.1f})")
    return ", ".join(issues) if issues else "ZERO_PENALTY"


def _compute_ipcw_weights(y_obs: np.ndarray, all_followup_hours: np.ndarray, clip_max: float = 5.0) -> np.ndarray:
    c_sorted = np.sort(np.asarray(all_followup_hours, dtype=np.float64))
    n_all = float(len(c_sorted))
    idx = np.searchsorted(c_sorted, np.asarray(y_obs, dtype=np.float64), side="right")
    g_prob = np.maximum((n_all - idx) / max(n_all, 1.0), 1.0 / clip_max)
    w = np.clip(1.0 / g_prob, 1.0, clip_max)
    return (w / np.mean(w)).astype(np.float32)


def _estimate_causal_drift_vol(track: str, cutoff_c: str, prior_vol: float = 18.0) -> Dict[str, float]:
    """Estimate per-provider 5-day P97 drift std strictly from data observed BEFORE cutoff C."""
    con = duckdb.connect(str(RAW_DB), read_only=True)
    try:
        if track == "F":
            cond = f"pay_time >= TIMESTAMP '2026-08-01' AND pay_time < TIMESTAMP '{cutoff_c}' AND CAST(pay_time AS DATE) != DATE '2026-08-31'"
            tcol = "pay_time"
        else:
            cond = f"issue_time >= TIMESTAMP '2026-08-01' AND issue_time < TIMESTAMP '{cutoff_c}' - INTERVAL 14 DAY AND sign_time < TIMESTAMP '{cutoff_c}' AND CAST(pay_time AS DATE) != DATE '2026-08-31'"
            tcol = "issue_time"
        q = f"""
        WITH blk AS (
            SELECT lgs_company_nm AS lsp,
                   FLOOR((CAST({tcol} AS DATE) - DATE '2026-08-01') / 5) AS b,
                   QUANTILE_CONT(y_total_hours, 0.97) AS p97
            FROM train WHERE {cond}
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
        # Shrink small-sample std smoothly toward prior_vol (shrinkage k=3 blocks)
        vol = (n_d * sd + 3.0 * prior_vol) / (n_d + 3.0)
        out[str(row["lsp"])] = round(float(np.clip(vol, 12.0, 40.0)), 2)
    return out


def run_v3_fold(
    track: str,
    fold_name: str,
    tier: str,
    smooth_mode: str = "stratified",
    target_transform: str = "blend",
    provider_gamma: float = 0.30,
    drift_scale: float = 0.80,
    half_life_days: Optional[float] = None,
    cal_half_life_days: float = 10.0,
    sample_mod: int = 1,
    max_rounds: int = 400,
) -> Dict:
    t0 = time.time()
    folds = TRACK_S_FOLDS if track == "S" else TRACK_F_FOLDS
    C = folds[fold_name]["C"]
    E = folds[fold_name]["E"]
    c_ts = pd.Timestamp(C)
    feat_tier_sql = "E3" if tier == "E4" else tier
    time_col = "issue_time" if track == "S" else "pay_time"
    samp_sql = f" AND (hash(pkg_no) % {sample_mod} = 0)" if sample_mod > 1 else ""

    drift_vol = _estimate_causal_drift_vol(track, C)
    print(
        f"\n[V3/{track}/{fold_name}/{tier}/xf={target_transform}/gam={provider_gamma}/mod={sample_mod}] "
        f"Starting (C={C}, E={E}) | causal_drift_vol={drift_vol}"
    )

    if track == "S":
        w1_start = (c_ts - pd.Timedelta(days=20)).strftime("%Y-%m-%d %H:%M:%S")
        w_end = (c_ts - pd.Timedelta(days=12)).strftime("%Y-%m-%d %H:%M:%S")
        tr_issued_where = f"issue_time < TIMESTAMP '{w_end}' AND CAST(pay_time AS DATE) != DATE '2026-08-31'{samp_sql}"
        eval_where = f"issue_time >= TIMESTAMP '{C}' AND issue_time < TIMESTAMP '{E}'{samp_sql}"

        df_all_pre = fetch_dataset("train", tr_issued_where, track="S", feature_tier=feat_tier_sql, fixed_asof=None, smooth_mode=smooth_mode)
        df_ev = fetch_dataset("train", eval_where, track="S", feature_tier=feat_tier_sql, fixed_asof=C, smooth_mode=smooth_mode)

        sign_pre = pd.to_datetime(df_all_pre["sign_time"])
        pay_pre = pd.to_datetime(df_all_pre["pay_time"])
        issue_pre = pd.to_datetime(df_all_pre["issue_time"])
        ev_pre = (sign_pre < c_ts).to_numpy()
        followup_all = ((c_ts - pay_pre).dt.total_seconds() / 3600.0).to_numpy(dtype=np.float64)

        df_tr_full = df_all_pre.loc[ev_pre].copy()
        ipcw_full = _compute_ipcw_weights(df_tr_full["y_total_hours"].to_numpy(dtype=np.float64), followup_all, clip_max=5.0)
        sparse_e2 = [c for c in E2_NUM_COLS if c in df_tr_full.columns and float(df_tr_full[c].notna().mean()) < 0.25]
        df_cal = df_all_pre.loc[(issue_pre >= pd.Timestamp(w1_start)).to_numpy()].copy()

        print(f"  rows: tr_full={len(df_tr_full):,}, cal={len(df_cal):,}, eval={len(df_ev):,}, masked_e2={len(sparse_e2)} ({time.time()-t0:.1f}s)")

        day_tr = ((pd.to_datetime(df_tr_full["issue_time"]) - pd.Timestamp("2026-08-01")).dt.days // 2).to_numpy()
        day_cal = ((pd.to_datetime(df_cal["issue_time"]) - pd.Timestamp("2026-08-01")).dt.days // 2).to_numpy()
        is_odd_tr = (day_tr % 2) == 1
        is_odd_cal = (day_cal % 2) == 1

        m0 = DecoupledQuantileModel(feat_tier_sql, V3_QUANTILE_ALPHAS, target_transform, provider_gamma, max_rounds).fit(
            df_tr_full.loc[is_odd_tr], time_col, C, half_life_days, extra_weights=ipcw_full[is_odd_tr], drop_sparse_cols=sparse_e2
        )
        p0 = m0.predict(df_cal.loc[~is_odd_cal], drop_sparse_cols=sparse_e2)

        m1 = DecoupledQuantileModel(feat_tier_sql, V3_QUANTILE_ALPHAS, target_transform, provider_gamma, max_rounds).fit(
            df_tr_full.loc[~is_odd_tr], time_col, C, half_life_days, extra_weights=ipcw_full[~is_odd_tr], drop_sparse_cols=sparse_e2
        )
        p1 = m1.predict(df_cal.loc[is_odd_cal], drop_sparse_cols=sparse_e2)

        base_cal = np.empty(len(df_cal), dtype=np.float64)
        spread_cal = np.empty(len(df_cal), dtype=np.float64)
        cdf_cal = np.empty((len(df_cal), len(V3_QUANTILE_ALPHAS)), dtype=np.float64)
        idx0, idx1 = np.where(~is_odd_cal)[0], np.where(is_odd_cal)[0]
        base_cal[idx0], base_cal[idx1] = p0["base_total"], p1["base_total"]
        spread_cal[idx0], spread_cal[idx1] = p0["spread_rem"], p1["spread_rem"]
        cdf_cal[idx0], cdf_cal[idx1] = p0["cdf_total"], p1["cdf_total"]
        cdf_alphas = p0["cdf_alphas"]

        refit_rounds = {
            bt: {a: max(50, int(round(1.10 * 0.5 * (m0.best_iters[bt][a] + m1.best_iters[bt][a])))) for a in V3_QUANTILE_ALPHAS}
            for bt in m0.best_iters
        }
        del m0, m1
        gc.collect()

        m_full = DecoupledQuantileModel(feat_tier_sql, V3_QUANTILE_ALPHAS, target_transform, provider_gamma, max_rounds).fit(
            df_tr_full, time_col, C, half_life_days, extra_weights=ipcw_full, fixed_rounds_by_bt=refit_rounds, drop_sparse_cols=sparse_e2
        )
        pred_ev = m_full.predict(df_ev, drop_sparse_cols=sparse_e2)
        del m_full, df_all_pre

        sign_cal = pd.to_datetime(df_cal["sign_time"])
        pay_cal = pd.to_datetime(df_cal["pay_time"])
        event_cal = (sign_cal < c_ts).to_numpy(dtype=np.int32)
        censor_h = ((c_ts - pay_cal).dt.total_seconds() / 3600.0).to_numpy(dtype=np.float64)
        y_cal_obs = np.where(event_cal == 1, df_cal["y_total_hours"].to_numpy(dtype=np.float64), censor_h)
        w_cal = None
    else:
        w1_start = (c_ts - pd.Timedelta(days=14)).strftime("%Y-%m-%d %H:%M:%S")
        w2_start = (c_ts - pd.Timedelta(days=7)).strftime("%Y-%m-%d %H:%M:%S")
        tr_all_where = f"pay_time < TIMESTAMP '{C}' AND CAST(pay_time AS DATE) != DATE '2026-08-31'{samp_sql}"
        eval_where = f"pay_time >= TIMESTAMP '{C}' AND pay_time < TIMESTAMP '{E}'{samp_sql}"

        df_tr_full = fetch_dataset("train", tr_all_where, track="F", feature_tier=feat_tier_sql, fixed_asof=None, smooth_mode=smooth_mode)
        df_ev = fetch_dataset("train", eval_where, track="F", feature_tier=feat_tier_sql, fixed_asof=C, smooth_mode=smooth_mode)

        pay_all = pd.to_datetime(df_tr_full["pay_time"])
        t_w1, t_w2 = pd.Timestamp(w1_start), pd.Timestamp(w2_start)
        df_cal = df_tr_full.loc[pay_all >= t_w1].copy()
        m_w1 = (pd.to_datetime(df_cal["pay_time"]) < t_w2).to_numpy()

        print(f"  rows: tr_full={len(df_tr_full):,}, cal_14d={len(df_cal):,}, eval={len(df_ev):,} ({time.time()-t0:.1f}s)")

        m0 = DecoupledQuantileModel(feat_tier_sql, V3_QUANTILE_ALPHAS, target_transform, provider_gamma, max_rounds).fit(
            df_tr_full.loc[pay_all < t_w1], time_col, w1_start, half_life_days
        )
        p0 = m0.predict(df_cal.loc[m_w1])

        m1 = DecoupledQuantileModel(feat_tier_sql, V3_QUANTILE_ALPHAS, target_transform, provider_gamma, max_rounds).fit(
            df_tr_full.loc[pay_all < t_w2], time_col, w2_start, half_life_days
        )
        p1 = m1.predict(df_cal.loc[~m_w1])

        base_cal = np.empty(len(df_cal), dtype=np.float64)
        spread_cal = np.empty(len(df_cal), dtype=np.float64)
        cdf_cal = np.empty((len(df_cal), len(V3_QUANTILE_ALPHAS)), dtype=np.float64)
        base_cal[m_w1], base_cal[~m_w1] = p0["base_total"], p1["base_total"]
        spread_cal[m_w1], spread_cal[~m_w1] = p0["spread_rem"], p1["spread_rem"]
        cdf_cal[m_w1], cdf_cal[~m_w1] = p0["cdf_total"], p1["cdf_total"]
        cdf_alphas = p0["cdf_alphas"]

        refit_rounds = {
            bt: {a: max(50, int(round(1.05 * m1.best_iters[bt][a]))) for a in V3_QUANTILE_ALPHAS}
            for bt in m1.best_iters
        }
        del m0, m1
        gc.collect()

        m_full = DecoupledQuantileModel(feat_tier_sql, V3_QUANTILE_ALPHAS, target_transform, provider_gamma, max_rounds).fit(
            df_tr_full, time_col, C, half_life_days, fixed_rounds_by_bt=refit_rounds
        )
        pred_ev = m_full.predict(df_ev)
        del m_full

        event_cal = None
        y_cal_obs = df_cal["y_total_hours"].to_numpy(dtype=np.float64)
        w_cal = compute_time_decay_weights(df_cal["pay_time"], ref_time=C, half_life_days=cal_half_life_days)

    g_cal = df_cal["lgs_company_nm"].to_numpy(dtype=str)
    e_cal = df_cal["elapsed_hours"].to_numpy(dtype=np.float64)
    y_ev_tot = df_ev["y_total_hours"].to_numpy(dtype=np.float64)
    g_ev = df_ev["lgs_company_nm"].to_numpy(dtype=str)
    e_ev = df_ev["elapsed_hours"].to_numpy(dtype=np.float64)

    uniq_g, cnt_g = np.unique(g_ev, return_counts=True)
    shares_ev = {str(k): float(c) / float(len(g_ev)) for k, c in zip(uniq_g, cnt_g)}

    del df_tr_full, df_cal, df_ev
    gc.collect()

    # 1. Raw
    m_raw = evaluate_predictions(g_ev, y_ev_tot, pred_ev["base_total"])

    # 2. Exact (deterministic zero-margin)
    cal_ex = AsymmetricJointCalibrator().fit(g_cal, y_cal_obs, base_cal, e_cal, event=event_cal, sample_weight=w_cal)
    m_ex = evaluate_predictions(g_ev, y_ev_tot, cal_ex.predict(g_ev, pred_ev["base_total"], e_ev))

    # 3. V2 Spread-Aware heuristic
    t_on, t_sev = compute_asymmetric_targets(shares_ev, base_margin_on=0.008, base_margin_sev=0.0055)
    cal_sp = SpreadAwareAsymmetricCalibrator(target_on=t_on, target_sev=t_sev).fit(
        g_cal, y_cal_obs, base_cal, spread_cal, e_cal, event=event_cal, sample_weight=w_cal
    )
    m_sp = evaluate_predictions(g_ev, y_ev_tot, cal_sp.predict(g_ev, pred_ev["base_total"], pred_ev["spread_rem"], e_ev))

    # 4. V3 Upgrade 2: Stochastic Drift Expected-Score Calibration (zero hand-tuned margins!)
    cal_st = StochasticDriftCalibrator(
        provider_shares=shares_ev, drift_scale=drift_scale, drift_vol_map=drift_vol
    ).fit(g_cal, y_cal_obs, base_cal, e_cal, event=event_cal, sample_weight=w_cal)
    m_st = evaluate_predictions(g_ev, y_ev_tot, cal_st.predict(g_ev, pred_ev["base_total"], e_ev))

    # 5. V3 Upgrade 1 + 2: Exact Parcel-Level 2-Multiplier Lagrangian CDF + Stochastic Drift!
    cal_lag = LagrangianCDFCalibrator(
        provider_shares=shares_ev, drift_scale=drift_scale, drift_vol_map=drift_vol
    ).fit(g_cal, y_cal_obs, base_cal, cdf_alphas, cdf_cal, e_cal, event=event_cal, sample_weight=w_cal)
    m_lag = evaluate_predictions(
        g_ev, y_ev_tot, cal_lag.predict(g_ev, pred_ev["base_total"], pred_ev["cdf_alphas"], pred_ev["cdf_total"], e_ev)
    )

    print(f"  [RAW       ] {_fmt(m_raw)} | {_worst(m_raw)}")
    print(f"  [EXACT     ] {_fmt(m_ex)} | {_worst(m_ex)}")
    print(f"  [SPREAD_V2 ] {_fmt(m_sp)} | {_worst(m_sp)}")
    print(f"  [STOCH_V3  ] {_fmt(m_st)} | offs={ {k: round(v,1) for k,v in cal_st.offsets.items()} } | {_worst(m_st)}")
    print(f"  [LAGRANG_V3] {_fmt(m_lag)} | mult={ {k: v for k,v in cal_lag.multipliers.items() if v} } | {_worst(m_lag)}")
    print(f"  Elapsed: {time.time()-t0:.1f}s")

    return {
        "track": track,
        "fold": fold_name,
        "tier": tier,
        "smooth_mode": smooth_mode,
        "target_transform": target_transform,
        "provider_gamma": provider_gamma,
        "drift_scale": drift_scale,
        "sample_mod": sample_mod,
        "causal_drift_vol": drift_vol,
        "elapsed_sec": round(time.time() - t0, 1),
        "raw": m_raw,
        "exact": m_ex,
        "spread_v2": m_sp,
        "stoch_v3": m_st,
        "stoch_offsets": {k: round(float(v), 2) for k, v in cal_st.offsets.items()},
        "lagrangian_v3": m_lag,
        "lagrangian_multipliers": {k: list(v) if v is not None else None for k, v in cal_lag.multipliers.items()},
        "lagrangian_offsets": {k: round(float(v), 2) for k, v in cal_lag.offsets.items()},
    }


def save_v3_summary(results: List[Dict], out_json: Path, out_md: Path) -> None:
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [
        "# V3 First-Principles Experiments Summary",
        "",
        "| Track | Fold | Tier | XF | Mod | Raw A | Exact A | SpreadV2 A (ME/on/sev) | StochV3 A (ME/on/sev) | LagrangianV3 A (ME/on/sev) | Worst (LagrangianV3) |",
        "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for r in results:
        sp, st, lg = r["spread_v2"], r["stoch_v3"], r["lagrangian_v3"]
        lines.append(
            f"| {r['track']} | {r['fold']} | {r['tier']} | {r['target_transform']} | 1/{r['sample_mod']} | "
            f"{r['raw']['A']:.2f} | {r['exact']['A']:.2f} | "
            f"{sp['A']:.2f} ({sp['ME']:.1f}/{sp['pen_ontime']:.1f}/{sp['pen_severe']:.1f}) | "
            f"**{st['A']:.2f}** ({st['ME']:.1f}/{st['pen_ontime']:.1f}/{st['pen_severe']:.1f}) | "
            f"**{lg['A']:.2f}** ({lg['ME']:.1f}/{lg['pen_ontime']:.1f}/{lg['pen_severe']:.1f}) | "
            f"{_worst(lg)} |"
        )
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-cache-only", action="store_true")
    ap.add_argument("--rebuild-cache", action="store_true")
    ap.add_argument("--tracks", nargs="+", default=["F"], choices=["S", "F"])
    ap.add_argument("--folds", nargs="+", default=None)
    ap.add_argument("--tiers", nargs="+", default=["E2"], choices=["E1", "E2", "E3", "E4"])
    ap.add_argument("--smooth-mode", type=str, default="stratified", choices=["stratified", "uniform"])
    ap.add_argument("--target-transform", type=str, default="blend", choices=["linear", "log1p", "blend"])
    ap.add_argument("--provider-gamma", type=float, default=0.30)
    ap.add_argument("--drift-scale", type=float, default=0.80)
    ap.add_argument("--half-life", type=float, default=14.0)
    ap.add_argument("--cal-half-life", type=float, default=10.0)
    ap.add_argument("--sample-mod", type=int, default=4, help="1=full data, 4=25% fast diagnostic")
    ap.add_argument("--max-rounds", type=int, default=400)
    ap.add_argument("--out-tag", type=str, default="v3/v3_exp")
    args = ap.parse_args()

    ensure_feature_cache(force_rebuild=args.rebuild_cache)
    if args.build_cache_only:
        print("V3 feature cache ready.")
        return

    out_json = V2_DIR / f"{args.out_tag}_results.json"
    out_md = V2_DIR / f"{args.out_tag}_summary.md"
    existing: List[Dict] = json.loads(out_json.read_text(encoding="utf-8")) if out_json.exists() else []
    by_key = {(r["track"], r["fold"], r["tier"], r.get("smooth_mode", "stratified"), r["target_transform"], r.get("provider_gamma", 0.3), r.get("drift_scale", 0.8), r["sample_mod"]): r for r in existing}

    for track in args.tracks:
        default_folds = list(TRACK_S_FOLDS.keys()) if track == "S" else list(TRACK_F_FOLDS.keys())
        folds_to_run = [f for f in (args.folds or default_folds) if f in default_folds]
        for fold in folds_to_run:
            for tier in args.tiers:
                hl = args.half_life if tier == "E4" else None
                res = run_v3_fold(
                    track=track,
                    fold_name=fold,
                    tier=tier,
                    smooth_mode=args.smooth_mode,
                    target_transform=args.target_transform,
                    provider_gamma=args.provider_gamma,
                    drift_scale=args.drift_scale,
                    half_life_days=hl,
                    cal_half_life_days=args.cal_half_life,
                    sample_mod=args.sample_mod,
                    max_rounds=args.max_rounds,
                )
                by_key[(track, fold, tier, args.smooth_mode, args.target_transform, args.provider_gamma, args.drift_scale, args.sample_mod)] = res
                ordered = sorted(by_key.values(), key=lambda x: (x["track"], x["fold"], x["tier"], str(x.get("smooth_mode")), x["target_transform"], x["sample_mod"]))
                save_v3_summary(ordered, out_json, out_md)

    print(f"\nSaved V3 results to {out_md} and {out_json}")


if __name__ == "__main__":
    main()
