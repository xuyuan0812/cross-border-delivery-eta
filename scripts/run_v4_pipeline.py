"""V4.1 Track F Evaluation (P1/P2/P3) & Official Full-Label Submission Pipeline.

Implements verified V4 + V4.1 upgrades (locked in config/v4.json):
  - H1: Track F full-label feature snapshots + fresh 14-day forward 2-block OOF [C-14, C)
        with per-block frozen strictly-causal fixed_asof snapshots
  - H2: Phase-invariant sliding 5-day causal channel-centered residual P97 drift vol
        (5-day lag self-join, n_eff=n_diff/5) + zero-mean symmetric quadrature (sym0)
  - H4: 1/share_k scaled KKT Lagrangian multiplier grid + empirical start_d + 6-knot V3 CDF
        (excluding unlearned q_low / q_low-24 from KKT candidates)
  - V4.1 verified gains (all passed mod=4 P1/P2/P3 gates):
        * _agg_sql excludes 2026-08-31 in both Track F & Track S (cache v2.2_20261126)
        * Early-stopping validation weights aligned with w_all[is_es]
        * lsp x state x city hierarchical smoothed wfc_rate / lm_p90 (use_city_stats=true)
        * Zero-overhead structural heterogeneity between lin/log branches (hetero_blend=true)
        * Training exponential time decay half_life_days=30.0
  - Locked config: E2 / tail_days / max_rounds=400 / quantile_set=v3 (6 knots).

Usage:
  # Local 25% check on P1/P2/P3:
  python -u scripts/run_v4_pipeline.py eval --folds P1 P2 P3 --sample-mod 4 --out-tag v4_mod4
  # Compute server full P1/P2/P3 evaluation:
  python -u scripts/run_v4_pipeline.py eval --folds P1 P2 P3 --sample-mod 1 --out-tag v4_full
  # Compute server official test submission (911,415 rows):
  python -u scripts/run_v4_pipeline.py submit --run-id f4-v4-submission-v1
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from f4.data import dump, open_cache
from f4.v2.calibration import (
    AsymmetricJointCalibrator,
    LagrangianCDFCalibrator,
    StochasticDriftCalibrator,
    V4_F_MU_GRID,
    estimate_causal_res_drift_vol,
    evaluate_predictions,
)
from f4.v2.cleaning import SNAPSHOT_DATES, TRACK_F_FOLDS
from f4.v2.features import RAW_DB, V2_DIR, ensure_feature_cache, fetch_dataset
from f4.v2.models import (
    DEFAULT_LGB_PARAMS,
    DecoupledQuantileModel,
    V3_QUANTILE_ALPHAS,
    V4_QUANTILE_ALPHAS,
    compute_time_decay_weights,
)
from scripts.submission_freeze import validate_csv, write_csv

CONFIG_PATH = ROOT / "config/v4.json"
EXPECTED_TEST = 911415
TEST_CUTOFF = "2026-09-21 00:00:00"


def _now() -> str:
    return datetime.now(ZoneInfo("Asia/Shanghai")).isoformat()


def _load_cfg(path: Path = CONFIG_PATH) -> Dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _resolve_alphas(cfg: Dict) -> Tuple[float, ...]:
    return V4_QUANTILE_ALPHAS if cfg.get("quantile_set", "v4") == "v4" else V3_QUANTILE_ALPHAS


def _build_refit_rounds(model: DecoupledQuantileModel, alphas: Tuple[float, ...], scale: float = 1.05) -> Dict:
    """Build per-business_tp refit rounds preserving independent lin/log convergence speeds."""
    out: Dict = {}
    for bt in model.best_iters:
        if bt in model.best_iters_by_xf:
            out[bt] = {
                xf: {a: max(50, int(round(scale * iters[a]))) for a in alphas}
                for xf, iters in model.best_iters_by_xf[bt].items()
            }
        else:
            out[bt] = {a: max(50, int(round(scale * model.best_iters[bt][a]))) for a in alphas}
    return out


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


HETERO_LOG_PARAMS: Dict = {
    "num_leaves": 31,
    "colsample_bytree": 0.65,
    "min_child_samples": 250,
    "extra_trees": True,
    "reg_lambda": 10.0,
    "seed": 2027,
}


def _resolve_snapshot_asof(ts_str: str) -> str:
    """Return latest strictly-causal snapshot date <= ts_str."""
    cands = [s for s in SNAPSHOT_DATES if s <= ts_str]
    if not cands:
        raise ValueError(f"No snapshot date <= {ts_str}")
    return max(cands)


def _resolve_f_mu_grid(cfg: Dict) -> Tuple[float, ...]:
    f_mu_min = cfg.get("f_mu_min", None)
    if f_mu_min is None:
        return V4_F_MU_GRID
    val = float(f_mu_min)
    return tuple(sorted(set((val,) + V4_F_MU_GRID)))


def _fetch_cal_blocks(
    cutoff_c: str,
    cfg: Dict,
    excluded_sql: str,
    samp_sql: str = "",
) -> Tuple[pd.DataFrame, pd.DataFrame, str, str]:
    """Fetch two calibration blocks separately with frozen strictly-causal fixed_asof snapshots."""
    c_ts = pd.Timestamp(cutoff_c)
    cal_days = int(cfg["cal_window_days"])
    half_days = cal_days // 2
    w1_start = (c_ts - pd.Timedelta(days=cal_days)).strftime("%Y-%m-%d %H:%M:%S")
    w2_start = (c_ts - pd.Timedelta(days=half_days)).strftime("%Y-%m-%d %H:%M:%S")
    asof_w1 = _resolve_snapshot_asof(w1_start)
    asof_w2 = _resolve_snapshot_asof(w2_start)

    use_ptl = bool(cfg.get("use_port_to_lm", False))
    use_city = bool(cfg.get("use_city_stats", False))
    w1_where = (
        f"pay_time >= TIMESTAMP '{w1_start}' AND pay_time < TIMESTAMP '{w2_start}' "
        f"AND CAST(pay_time AS DATE) NOT IN ({excluded_sql}){samp_sql}"
    )
    w2_where = (
        f"pay_time >= TIMESTAMP '{w2_start}' AND pay_time < TIMESTAMP '{cutoff_c}' "
        f"AND CAST(pay_time AS DATE) NOT IN ({excluded_sql}){samp_sql}"
    )
    df_cal_w1 = fetch_dataset(
        "train", w1_where, "F", cfg["tier"], fixed_asof=asof_w1,
        smooth_mode=cfg["smooth_mode"], threads=cfg["cache_threads"],
        use_port_to_lm=use_ptl, use_city_stats=use_city,
    )
    df_cal_w2 = fetch_dataset(
        "train", w2_where, "F", cfg["tier"], fixed_asof=asof_w2,
        smooth_mode=cfg["smooth_mode"], threads=cfg["cache_threads"],
        use_port_to_lm=use_ptl, use_city_stats=use_city,
    )
    return df_cal_w1, df_cal_w2, asof_w1, asof_w2


def _train_oof_and_full(
    cutoff_c: str,
    df_tr_full: pd.DataFrame,
    df_cal_w1: pd.DataFrame,
    df_cal_w2: pd.DataFrame,
    df_target: pd.DataFrame,
    cfg: Dict,
    alphas: Tuple[float, ...],
) -> Tuple[pd.DataFrame, Dict[str, np.ndarray], Dict[str, np.ndarray], Dict]:
    """H1: Fresh 14-day forward 2-block OOF [C-14, C-7) & [C-7, C) + full refit on pay_time < C."""
    c_ts = pd.Timestamp(cutoff_c)
    cal_days = int(cfg["cal_window_days"])
    half_days = cal_days // 2
    w1_start = (c_ts - pd.Timedelta(days=cal_days)).strftime("%Y-%m-%d %H:%M:%S")
    w2_start = (c_ts - pd.Timedelta(days=half_days)).strftime("%Y-%m-%d %H:%M:%S")
    t_w1, t_w2 = pd.Timestamp(w1_start), pd.Timestamp(w2_start)

    pay_all = pd.to_datetime(df_tr_full["pay_time"])
    df_cal = pd.concat([df_cal_w1, df_cal_w2], ignore_index=True)
    n_w1 = len(df_cal_w1)
    m_w1 = np.zeros(len(df_cal), dtype=bool)
    m_w1[:n_w1] = True

    tr_hl = cfg.get("train_half_life_days", None)
    tr_hl = float(tr_hl) if tr_hl is not None else None
    log_ov = HETERO_LOG_PARAMS if bool(cfg.get("hetero_blend", False)) else None

    m_kwargs = dict(
        feature_tier=cfg["tier"],
        alphas=alphas,
        target_transform=cfg["target_transform"],
        provider_gamma=float(cfg["provider_gamma"]),
        max_rounds=int(cfg["max_rounds"]),
        early_stopping_rounds=int(cfg["early_stopping_rounds"]),
        es_mode=str(cfg.get("es_mode", "stratified_recent")),
        use_port_to_lm=bool(cfg.get("use_port_to_lm", False)),
        use_city_stats=bool(cfg.get("use_city_stats", False)),
        log_params_override=log_ov,
    )

    m0 = DecoupledQuantileModel(**m_kwargs).fit(
        df_tr_full.loc[pay_all < t_w1], "pay_time", w1_start, half_life_days=tr_hl
    )
    p0 = m0.predict(df_cal_w1)

    m1 = DecoupledQuantileModel(**m_kwargs).fit(
        df_tr_full.loc[pay_all < t_w2], "pay_time", w2_start, half_life_days=tr_hl
    )
    p1 = m1.predict(df_cal_w2)

    base_cal = np.empty(len(df_cal), dtype=np.float64)
    cdf_cal = np.empty((len(df_cal), len(alphas)), dtype=np.float64)
    base_cal[m_w1], base_cal[~m_w1] = p0["base_total"], p1["base_total"]
    cdf_cal[m_w1], cdf_cal[~m_w1] = p0["cdf_total"], p1["cdf_total"]
    oof_pred = {"base_total": base_cal, "cdf_total": cdf_cal, "cdf_alphas": p0["cdf_alphas"]}

    refit_rounds = _build_refit_rounds(m1, alphas, scale=1.05)
    del m0, m1
    gc.collect()

    m_full = DecoupledQuantileModel(**m_kwargs).fit(
        df_tr_full, "pay_time", cutoff_c, half_life_days=tr_hl, fixed_rounds_by_bt=refit_rounds
    )
    target_pred = m_full.predict(df_target)
    del m_full
    gc.collect()
    return df_cal, oof_pred, target_pred, refit_rounds


def run_eval_fold(fold_name: str, cfg: Dict, sample_mod: int = 4) -> Dict:
    t0 = time.time()
    C = TRACK_F_FOLDS[fold_name]["C"]
    E = TRACK_F_FOLDS[fold_name]["E"]
    alphas = _resolve_alphas(cfg)
    samp_sql = f" AND (hash(pkg_no) % {sample_mod} = 0)" if sample_mod > 1 else ""
    excluded = ", ".join(f"DATE '{d}'" for d in cfg["train_exclude_pay_dates"])
    tr_where = f"pay_time < TIMESTAMP '{C}' AND CAST(pay_time AS DATE) NOT IN ({excluded}){samp_sql}"
    ev_where = f"pay_time >= TIMESTAMP '{C}' AND pay_time < TIMESTAMP '{E}'{samp_sql}"

    res_vol = estimate_causal_res_drift_vol("F", C, RAW_DB)
    print(f"\n[V4/F/{fold_name}/{cfg['tier']}/q={len(alphas)}/mod={sample_mod}] Starting (C={C}, E={E})", flush=True)
    print(f"  causal_res_drift_vol={res_vol}", flush=True)

    use_ptl = bool(cfg.get("use_port_to_lm", False))
    use_city = bool(cfg.get("use_city_stats", False))
    df_tr = fetch_dataset(
        "train", tr_where, "F", cfg["tier"], fixed_asof=None,
        smooth_mode=cfg["smooth_mode"], threads=cfg["cache_threads"],
        use_port_to_lm=use_ptl, use_city_stats=use_city,
    )
    df_cal_w1, df_cal_w2, asof_w1, asof_w2 = _fetch_cal_blocks(C, cfg, excluded, samp_sql=samp_sql)
    df_ev = fetch_dataset(
        "train", ev_where, "F", cfg["tier"], fixed_asof=C,
        smooth_mode=cfg["smooth_mode"], threads=cfg["cache_threads"],
        use_port_to_lm=use_ptl, use_city_stats=use_city,
    )
    print(f"  rows: tr={len(df_tr):,}, cal=({len(df_cal_w1):,}@{asof_w1[:10]}+{len(df_cal_w2):,}@{asof_w2[:10]}), ev={len(df_ev):,} ({time.time()-t0:.1f}s)", flush=True)

    df_cal, oof_pred, ev_pred, refit_rounds = _train_oof_and_full(C, df_tr, df_cal_w1, df_cal_w2, df_ev, cfg, alphas)
    del df_cal_w1, df_cal_w2

    g_cal = df_cal["lgs_company_nm"].to_numpy(dtype=str)
    y_cal = df_cal["y_total_hours"].to_numpy(dtype=np.float64)
    e_cal = df_cal["elapsed_hours"].to_numpy(dtype=np.float64)
    w_cal = compute_time_decay_weights(df_cal["pay_time"], ref_time=C, half_life_days=float(cfg["cal_half_life_days"]))

    g_ev = df_ev["lgs_company_nm"].to_numpy(dtype=str)
    y_ev = df_ev["y_total_hours"].to_numpy(dtype=np.float64)
    e_ev = df_ev["elapsed_hours"].to_numpy(dtype=np.float64)
    uniq_g, cnt_g = np.unique(g_ev, return_counts=True)
    shares_ev = {str(k): float(c) / float(len(g_ev)) for k, c in zip(uniq_g, cnt_g)}

    del df_tr, df_cal, df_ev
    gc.collect()

    m_raw = evaluate_predictions(g_ev, y_ev, ev_pred["base_total"])

    cal_ex = AsymmetricJointCalibrator().fit(g_cal, y_cal, oof_pred["base_total"], e_cal, sample_weight=w_cal)
    m_ex = evaluate_predictions(g_ev, y_ev, cal_ex.predict(g_ev, ev_pred["base_total"], e_ev))

    cal_st = StochasticDriftCalibrator(
        provider_shares=shares_ev,
        drift_scale=float(cfg["drift_scale"]),
        drift_vol_map=res_vol,
        drift_mode=str(cfg["drift_mode"]),
        emp_start_d=bool(cfg["emp_start_d"]),
    ).fit(g_cal, y_cal, oof_pred["base_total"], e_cal, sample_weight=w_cal)
    m_st = evaluate_predictions(g_ev, y_ev, cal_st.predict(g_ev, ev_pred["base_total"], e_ev))

    f_mu_grid = _resolve_f_mu_grid(cfg)
    cal_v4 = LagrangianCDFCalibrator(
        provider_shares=shares_ev,
        drift_scale=float(cfg["drift_scale"]),
        drift_vol_map=res_vol,
        drift_mode=str(cfg["drift_mode"]),
        scaled_grid=bool(cfg["scaled_grid"]),
        f_mu_grid=f_mu_grid,
        emp_start_d=bool(cfg["emp_start_d"]),
    ).fit(g_cal, y_cal, oof_pred["base_total"], oof_pred["cdf_alphas"], oof_pred["cdf_total"], e_cal, sample_weight=w_cal)
    m_v4 = evaluate_predictions(
        g_ev, y_ev, cal_v4.predict(g_ev, ev_pred["base_total"], ev_pred["cdf_alphas"], ev_pred["cdf_total"], e_ev)
    )

    m_v4_fmu015 = None
    if bool(cfg.get("also_eval_fmu015", False)):
        f_mu_015 = tuple(sorted(set((0.15,) + V4_F_MU_GRID)))
        cal_015 = LagrangianCDFCalibrator(
            provider_shares=shares_ev,
            drift_scale=float(cfg["drift_scale"]),
            drift_vol_map=res_vol,
            drift_mode=str(cfg["drift_mode"]),
            scaled_grid=bool(cfg["scaled_grid"]),
            f_mu_grid=f_mu_015,
            emp_start_d=bool(cfg["emp_start_d"]),
        ).fit(g_cal, y_cal, oof_pred["base_total"], oof_pred["cdf_alphas"], oof_pred["cdf_total"], e_cal, sample_weight=w_cal)
        m_v4_fmu015 = evaluate_predictions(
            g_ev, y_ev, cal_015.predict(g_ev, ev_pred["base_total"], ev_pred["cdf_alphas"], ev_pred["cdf_total"], e_ev)
        )

    print(f"  [RAW       ] {_fmt(m_raw)} | {_worst(m_raw)}", flush=True)
    print(f"  [EXACT     ] {_fmt(m_ex)} | {_worst(m_ex)}", flush=True)
    print(f"  [STOCH_V4  ] {_fmt(m_st)} | {_worst(m_st)}", flush=True)
    print(f"  [LAGRANG_V4] {_fmt(m_v4)} | {_worst(m_v4)}", flush=True)
    if m_v4_fmu015 is not None:
        print(f"  [LAG_FMU015] {_fmt(m_v4_fmu015)} | {_worst(m_v4_fmu015)}", flush=True)
    print(f"  Elapsed: {time.time()-t0:.1f}s", flush=True)

    res_out = {
        "fold": fold_name,
        "config": cfg,
        "sample_mod": sample_mod,
        "causal_res_drift_vol": res_vol,
        "elapsed_sec": round(time.time() - t0, 1),
        "raw": m_raw,
        "exact": m_ex,
        "stoch_v4": m_st,
        "lagrangian_v4": m_v4,
        "lagrangian_offsets": {k: round(float(v), 2) for k, v in cal_v4.offsets.items()},
        "lagrangian_multipliers": {k: [round(x, 1) for x in v] if v is not None else None for k, v in cal_v4.multipliers.items()},
    }
    if m_v4_fmu015 is not None:
        res_out["lagrangian_v4_fmu015"] = m_v4_fmu015
    return res_out


def run_submit(run_id: str, cfg: Dict) -> None:
    if not run_id or Path(run_id).name != run_id or run_id in (".", ".."):
        raise ValueError("Unsafe run_id")
    out_dir = ROOT / "runs" / run_id
    out_dir.mkdir(parents=True, exist_ok=False)

    t0 = time.time()
    alphas = _resolve_alphas(cfg)
    excluded = ", ".join(f"DATE '{d}'" for d in cfg["train_exclude_pay_dates"])
    tr_where = f"pay_time < TIMESTAMP '{TEST_CUTOFF}' AND CAST(pay_time AS DATE) NOT IN ({excluded})"

    res_vol = estimate_causal_res_drift_vol("F", TEST_CUTOFF, RAW_DB)
    print(f"[V4 SUBMIT {run_id}] cutoff={TEST_CUTOFF}, tier={cfg['tier']}, q={len(alphas)}", flush=True)
    print(f"  causal_res_drift_vol={res_vol}", flush=True)

    use_ptl = bool(cfg.get("use_port_to_lm", False))
    use_city = bool(cfg.get("use_city_stats", False))
    df_tr = fetch_dataset(
        "train", tr_where, "F", cfg["tier"], fixed_asof=None,
        smooth_mode=cfg["smooth_mode"], threads=cfg["cache_threads"],
        use_port_to_lm=use_ptl, use_city_stats=use_city,
    )
    df_cal_w1, df_cal_w2, asof_w1, asof_w2 = _fetch_cal_blocks(TEST_CUTOFF, cfg, excluded, samp_sql="")
    df_te = fetch_dataset(
        "test", "TRUE", "F", cfg["tier"], fixed_asof=TEST_CUTOFF, include_target=False,
        smooth_mode=cfg["smooth_mode"], threads=cfg["cache_threads"],
        use_port_to_lm=use_ptl, use_city_stats=use_city,
    )
    if len(df_te) != EXPECTED_TEST:
        raise ValueError(f"Expected {EXPECTED_TEST} test rows, got {len(df_te)}")

    # Read exact raw elapsed_hours from cache/data.duckdb for floor verification
    with open_cache(RAW_DB, verify_sources=True) as con:
        raw_te = con.execute("SELECT pkg_no, elapsed_hours FROM test").fetchdf()
    df_te = df_te.drop(columns=["elapsed_hours"]).merge(raw_te, on="pkg_no", how="inner", validate="one_to_one")
    if len(df_te) != EXPECTED_TEST:
        raise ValueError("Test ID alignment mismatch")

    print(f"  cal blocks: ({len(df_cal_w1):,}@{asof_w1[:10]}+{len(df_cal_w2):,}@{asof_w2[:10]})", flush=True)
    df_cal, oof_pred, te_pred, refit_rounds = _train_oof_and_full(TEST_CUTOFF, df_tr, df_cal_w1, df_cal_w2, df_te, cfg, alphas)
    del df_cal_w1, df_cal_w2

    g_cal = df_cal["lgs_company_nm"].to_numpy(dtype=str)
    y_cal = df_cal["y_total_hours"].to_numpy(dtype=np.float64)
    e_cal = df_cal["elapsed_hours"].to_numpy(dtype=np.float64)
    w_cal = compute_time_decay_weights(df_cal["pay_time"], ref_time=TEST_CUTOFF, half_life_days=float(cfg["cal_half_life_days"]))

    g_te = df_te["lgs_company_nm"].to_numpy(dtype=str)
    e_te = df_te["elapsed_hours"].to_numpy(dtype=np.float64)
    uniq_g, cnt_g = np.unique(g_te, return_counts=True)
    shares_te = {str(k): float(c) / float(len(g_te)) for k, c in zip(uniq_g, cnt_g)}

    cal_v4 = LagrangianCDFCalibrator(
        provider_shares=shares_te,
        drift_scale=float(cfg["drift_scale"]),
        drift_vol_map=res_vol,
        drift_mode=str(cfg["drift_mode"]),
        scaled_grid=bool(cfg["scaled_grid"]),
        f_mu_grid=_resolve_f_mu_grid(cfg),
        emp_start_d=bool(cfg["emp_start_d"]),
    ).fit(g_cal, y_cal, oof_pred["base_total"], oof_pred["cdf_alphas"], oof_pred["cdf_total"], e_cal, sample_weight=w_cal)

    pred_hours = cal_v4.predict(g_te, te_pred["base_total"], te_pred["cdf_alphas"], te_pred["cdf_total"], e_te)
    sub_path = out_dir / "submission.csv"
    source_df = df_te[["pkg_no", "elapsed_hours"]]
    receipt = write_csv(sub_path, source_df, pred_hours)
    if validate_csv(sub_path, source_df.iloc[::-1]) != receipt:
        raise ValueError("Submission CSV write-back verification failed")

    # Save provider summary for instant sanity audit
    summary = (
        pd.DataFrame({"lgs_company_nm": g_te, "pred_hours": pred_hours, "elapsed_hours": e_te})
        .groupby("lgs_company_nm", as_index=False)
        .agg(n=("pred_hours", "size"), pred_mean=("pred_hours", "mean"), pred_p50=("pred_hours", "median"), pred_p90=("pred_hours", lambda s: float(np.quantile(s, 0.90))))
    )
    summary.to_csv(out_dir / "provider_summary.csv", index=False)

    manifest = {
        "run_id": run_id,
        "finished": _now(),
        "elapsed_sec": round(time.time() - t0, 1),
        "cutoff": TEST_CUTOFF,
        "config": cfg,
        "causal_res_drift_vol": res_vol,
        "target_shares": shares_te,
        "offsets": {k: round(float(v), 4) for k, v in cal_v4.offsets.items()},
        "multipliers": {k: [round(x, 2) for x in v] if v is not None else None for k, v in cal_v4.multipliers.items()},
        "overall_pred_mean": round(float(np.mean(pred_hours)), 4),
        "receipt": receipt,
    }
    dump(out_dir / "manifest.json", manifest)
    print(f"[V4 SUBMIT {run_id}] DONE in {time.time()-t0:.1f}s | pred_mean={manifest['overall_pred_mean']:.2f}h", flush=True)
    print(summary.to_string(index=False), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_ev = sub.add_parser("eval", help="Evaluate V4 on Track F P1/P2/P3")
    p_ev.add_argument("--folds", nargs="+", default=["P1", "P2", "P3"], choices=list(TRACK_F_FOLDS))
    p_ev.add_argument("--sample-mod", type=int, default=4)
    p_ev.add_argument("--tier", type=str, default=None, choices=["E2", "E3", "E3_LITE"])
    p_ev.add_argument("--use-port-to-lm", action="store_true", default=False)
    p_ev.add_argument("--use-city-stats", action="store_true", default=False)
    p_ev.add_argument("--hetero-blend", action="store_true", default=False)
    p_ev.add_argument("--train-half-life", type=float, default=None)
    p_ev.add_argument("--f-mu-min", type=float, default=None)
    p_ev.add_argument("--also-eval-fmu015", action="store_true", default=False)
    p_ev.add_argument("--model-threads", type=int, default=None)
    p_ev.add_argument("--out-tag", type=str, default="v4/v4_eval")

    p_sub = sub.add_parser("submit", help="Generate verified V4 official test submission")
    p_sub.add_argument("--run-id", required=True)
    p_sub.add_argument("--tier", type=str, default=None, choices=["E2", "E3", "E3_LITE"])
    p_sub.add_argument("--model-threads", type=int, default=None)

    args = ap.parse_args()
    cfg = _load_cfg()
    if args.tier is not None:
        cfg["tier"] = args.tier
    if args.model_threads is not None:
        cfg["model_threads"] = int(args.model_threads)
    if args.cmd == "eval":
        if args.use_port_to_lm:
            cfg["use_port_to_lm"] = True
        if args.use_city_stats:
            cfg["use_city_stats"] = True
        if args.hetero_blend:
            cfg["hetero_blend"] = True
        if args.train_half_life is not None:
            cfg["train_half_life_days"] = float(args.train_half_life)
        if args.f_mu_min is not None:
            cfg["f_mu_min"] = float(args.f_mu_min)
        if args.also_eval_fmu015:
            cfg["also_eval_fmu015"] = True
    DEFAULT_LGB_PARAMS["num_threads"] = int(cfg["model_threads"])
    ensure_feature_cache(force_rebuild=False)

    if args.cmd == "eval":
        results = [run_eval_fold(f, cfg, sample_mod=args.sample_mod) for f in args.folds]
        out_json = V2_DIR / f"{args.out_tag}_results.json"
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        mean_a = float(np.mean([r["lagrangian_v4"]["A"] for r in results]))
        worst_a = float(np.max([r["lagrangian_v4"]["A"] for r in results]))
        print(f"\n[V4 SUMMARY] Mean A={mean_a:.2f}, Worst A={worst_a:.2f} -> saved to {out_json}", flush=True)
        if cfg.get("also_eval_fmu015"):
            mean_a15 = float(np.mean([r["lagrangian_v4_fmu015"]["A"] for r in results]))
            worst_a15 = float(np.max([r["lagrangian_v4_fmu015"]["A"] for r in results]))
            print(f"[V4 SUMMARY f_mu=0.15] Mean A={mean_a15:.2f}, Worst A={worst_a15:.2f}", flush=True)
    else:
        run_submit(args.run_id, cfg)


if __name__ == "__main__":
    main()
