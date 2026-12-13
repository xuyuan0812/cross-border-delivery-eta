"""V2.1 DuckDB vectorized strictly-causal feature engine (E1 / E2 / E3).

Builds a reusable read-only feature cache at cache/v2_features.duckdb from
cache/data.duckdb (never modifying cache/data.duckdb or any protected files).

V2.1 highlights:
1. Fixes all 3 cleaning.py anchor bugs & adds flt_delay_h, sub_wh_h, lm_tr_h, broader cust_w_h.
2. Adds newly mined high-signal granularities:
   - lgs x end_airport x state -> end_airport x state -> lgs x state (85h US distance spread)
   - start_airport x end_airport -> end_airport (90-117h air corridor spread)
   - Stationary 14d rolling causal postcode daily rate (pc_rate_14d, zero train/test scale drift)
   - Explicit BT_0001 x elapsed_hours, 06:00 cutoff, cyclic hour/dow features, send_country_nm.
3. Quantile-stratified Empirical-Bayes smoothing (query-time configurable for zero-cost A/B):
   - Default 'stratified': P50 m=20, P80 m=30, P90 m=45, P97 m=100, rate m=50
     (calibrated to odd/even split-half sampling variance ratio P97 ~ 5-6x P90).
   - Ablation 'uniform': m=100 across all quantiles.
   - Uses each stage's OWN non-null completion count (cnt_wh, cnt_pf, cnt_lm, etc.).
4. Track S early-snapshot guard: asof < 2026-08-18 emits NULL for mature target/LM quantiles
   instead of poisoned right-censored 45h..210h values.
5. De-fingerprinted E3 causal load features: drops raw absolute global/provider daily volumes;
   uses stationary 3d/14d surge ratios, within-provider channel/airport mix shares, and 3d elapsed.
"""

from __future__ import annotations

import gc
import time
from pathlib import Path
from typing import Dict, List, Optional

import duckdb
import numpy as np
import pandas as pd

from .cleaning import (
    AIR_PAIR_KEY_SQL,
    AP_STATE_KEY_SQL,
    LSP_AP_KEY_SQL,
    LSP_AP_STATE_KEY_SQL,
    LSP_STATE_CITY_KEY_SQL,
    LSP_STATE_KEY_SQL,
    ROUTE_COARSE_SQL,
    ROUTE_KEY_SQL,
    SNAPSHOT_DATES,
    STAGE_BASE_CTE_SQL,
    UNIT_WEIGHT_CLEAN_SQL,
    WEIGHT_CLEAN_SQL,
    WEIGHT_IS_OUTLIER_SQL,
)

ROOT = Path(__file__).resolve().parents[2]
RAW_DB = ROOT / "cache/data.duckdb"
V2_DIR = ROOT / "reports/v2"
FEAT_DB = ROOT / "cache/v2_features.duckdb"

CACHE_SCHEMA_VERSION = "v2.2_20261126"

SMOOTH_PRESETS: Dict[str, Dict[str, float]] = {
    "stratified": {
        "p50": 20.0,
        "p80": 30.0,
        "p90": 45.0,
        "p97": 100.0,
        "rate": 50.0,
        "wait": 30.0,
    },
    "uniform": {
        "p50": 100.0,
        "p80": 100.0,
        "p90": 100.0,
        "p97": 100.0,
        "rate": 100.0,
        "wait": 100.0,
    },
}

CAT_COLS: List[str] = [
    "lgs_company_nm",
    "shpp_chnl",
    "mode_category",
    "business_tp",
    "operation_type",
    "stk_cate_tp_nm",
    "combine_flag",
    "combine_type",
    "start_airport_cd",
    "end_airport_cd",
    "route_cat",
    "sale_area",
    "send_country_nm",
    "shpp_prvn_nm",
    "shpp_city_nm",
    "route_key",
    "air_pair_key",
    "ap_state_key",
]

E1_NUM_COLS: List[str] = [
    "pkg_goods_cnt",
    "log_pkg_goods_cnt",
    "weight_clean",
    "unit_weight_clean",
    "weight_is_outlier",
    "elapsed_hours",
    "log_elapsed_hours",
    "bt1_elapsed_hours",
    "pay_dow",
    "pay_hour",
    "issue_dow",
    "issue_hour",
    "issue_hour_sin",
    "issue_hour_cos",
    "is_after_06_issue",
    "is_weekend_issue",
    "is_combine",
    "pc_rate_14d",
]

E2_NUM_COLS: List[str] = [
    # Smoothed channel -> physical route cold-start fallback features
    "ch_hist_cnt",
    "ch_eff_rem_p50",
    "ch_eff_rem_p80",
    "ch_eff_rem_p90",
    "ch_eff_rem_p97",
    "ch_eff_rem_rec7_p50",
    "ch_eff_rem_rec7_p90",
    "ch_eff_rem_rec7_p97",
    "ch_eff_rem_safe_p90",
    "ch_eff_rem_safe_p97",
    "ch_eff_rem_drift_p90",
    "ch_eff_rem_drift_p97",
    # Stage 1: Warehouse / 3P Merchant Dispatch
    "ch_eff_wh_p50",
    "ch_eff_wh_rec7_p90",
    "ch_eff_wh_drift_p90",
    # Branch A: Sub-warehouse consolidation transfer (MC_0002/0004)
    "ch_eff_sub_wh_p50",
    "ch_eff_sub_wh_p90",
    # Branch B: Pre-flight queue, takeoff delay, flight duration, customs wait
    "ch_eff_pre_flt_p90",
    "ch_eff_pre_flt_rec7_p90",
    "ch_eff_pre_flt_drift_p90",
    "ch_eff_flt_delay_rec7_p90",
    "ch_eff_flt_p50",
    "ch_eff_cust_rec7_p90",
    # Stage 3: US linehaul transit (outsend-accept) & unified last-mile (sign-accept)
    "ch_eff_lm_tr_rec7_p90",
    "ch_eff_lm_p50",
    "ch_eff_lm_p90",
    "ch_eff_lm_rec7_p90",
    "ch_eff_lm_drift_p90",
    # Anomaly 3: Self-pickup rate & Winsorized wait
    "ch_eff_wfc_rate",
    "ch_eff_wfc_wait_p90",
    # Physical route pure baseline (directly stabilizes unseen channels CH_0051/0053/0032)
    "rt_rem_p50",
    "rt_rem_p90",
    "rt_rem_p97",
    "rt_rem_rec7_p90",
    "rt_pre_flt_rec7_p90",
    "rt_lm_rec7_p90",
    # NEW: Air corridor (start_airport x end_airport) smoothed -> route
    "air_eff_rem_p50",
    "air_eff_rem_p90",
    "air_eff_rem_p97",
    "air_eff_pre_flt_p90",
    "air_eff_pre_flt_rec7_p90",
    "air_eff_flt_delay_rec7_p90",
    "air_eff_flt_p50",
    # NEW: Provider x end_airport x state -> end_airport x state -> provider x state (85h US distance!)
    "las_eff_rem_p50",
    "las_eff_rem_p90",
    "las_eff_rem_p97",
    "las_eff_lm_p50",
    "las_eff_lm_p90",
    "las_eff_lm_rec7_p90",
    "las_eff_lm_tr_rec7_p90",
    "aps_lm_p90",
    # Smoothed Provider x end_airport (captures LSP_0007 x EA_0001 localized overload)
    "la_eff_rem_p90",
    "la_eff_rem_rec7_p90",
    "la_eff_rem_rec7_p97",
    "la_eff_lm_p90",
    "la_eff_lm_rec7_p90",
    "la_eff_lm_drift_p90",
    "la_eff_pre_flt_rec7_p90",
    "la_eff_flt_delay_rec7_p90",
    # Smoothed Provider x state (captures LSP_0008 degradation, LSP_0004 125h state spread, LSP_0002 WFC)
    "ls_eff_rem_p90",
    "ls_eff_rem_p97",
    "ls_eff_rem_rec7_p90",
    "ls_eff_lm_p90",
    "ls_eff_lm_rec7_p90",
    "ls_eff_lm_drift_p90",
    "ls_eff_lm_tr_rec7_p90",
    "ls_eff_wfc_rate",
    "ls_eff_wfc_wait_p90",
    # Provider overall anchor
    "lsp_rem_p90",
    "lsp_rem_rec7_p90",
    "lsp_rem_rec7_p97",
    "lsp_lm_rec7_p90",
]

# De-fingerprinted stationary E3 load / mix / upstream-backlog features
E3_NUM_COLS: List[str] = [
    "ch_load_ratio_3_14",
    "ch_load_ratio_3_30",
    "la_load_ratio_3_14",
    "la_load_ratio_3_30",
    "ap_load_ratio_3_14",
    "ap_load_ratio_3_30",
    "wh_load_ratio_3_14",
    "lsp_load_ratio_3_14",
    "glob_load_ratio_3_14",
    "ch_share_in_lsp_3d",
    "la_share_in_lsp_3d",
    "ch_elap_p50_3d",
    "ch_elap_p90_3d",
    "wh_elap_p90_3d",
    "lsp_elap_p90_3d",
]

# E3-Lite: 4 local relative load ratios with NULL->1.0 (no global daily calendar fingerprint)
E3_LITE_NUM_COLS: List[str] = [
    "ch_load_ratio_3_14",
    "la_load_ratio_3_14",
    "la_load_ratio_3_30",
    "ap_load_ratio_3_14",
]

# Optional Phase 2 feature group: port_to_lm_h (LSP_0003 / OT_0002) + las_eff_rem_rec7_p90
PORT_TO_LM_NUM_COLS: List[str] = [
    "ch_eff_ptl_p50",
    "ch_eff_ptl_p90",
    "ch_eff_ptl_rec7_p90",
    "ch_eff_ptl_drift_p90",
    "la_eff_ptl_rec7_p90",
    "las_eff_ptl_p90",
    "las_eff_ptl_rec7_p90",
    "las_eff_rem_rec7_p90",
]

# Optional Phase 2 feature group: lsp x state x city hierarchical smoothed wfc_rate / lm_p90
CITY_NUM_COLS: List[str] = [
    "lsc_eff_wfc_rate",
    "lsc_eff_lm_p90",
]


def _agg_sql(key_col: str, track: str, asof_ts: str, strict: bool = False) -> str:
    """Build DuckDB aggregation SQL for one (granularity, track, asof_ts) snapshot."""
    ts = f"TIMESTAMP '{asof_ts}'"
    if track == "S":
        # Strictly causal online regime:
        # - Base target/LM/WFC require 14d maturity (issue_time < C - 14d AND sign_time < C)
        #   so early August snapshots (< 08-18) stay NULL instead of emitting poisoned
        #   right-censored quantiles (45h..210h) that act as a hidden calendar clock!
        # - Recent 7d completion-time target/LM also gated to asof_ts >= 08-18.
        # - Early 43-node stages (wh, sub_wh, pre_flt, flt_delay, flt, cust, lm_tr)
        #   complete in 1-7 days and use strictly stage_end_ts < C.
        base_rem_cond = f"(sign_time < {ts} AND issue_time < {ts} - INTERVAL 14 DAY)"
        rec_rem_cond = (
            f"(sign_time < {ts} AND sign_time >= {ts} - INTERVAL 7 DAY "
            f"AND {ts} >= TIMESTAMP '2026-08-18 00:00:00')"
        )
        base_wh_cond = f"(wh_out_ts < {ts})"
        rec_wh_cond = f"(wh_out_ts < {ts} AND wh_out_ts >= {ts} - INTERVAL 7 DAY)"
        base_sub_wh_cond = f"(sub_wh_ts < {ts})"
        base_pf_cond = f"(pre_flt_ts < {ts})"
        rec_pf_cond = f"(pre_flt_ts < {ts} AND pre_flt_ts >= {ts} - INTERVAL 7 DAY)"
        base_flt_cond = f"(flt_ts < {ts})"
        rec_cust_cond = f"(cust_ts < {ts} AND cust_ts >= {ts} - INTERVAL 7 DAY)"
        base_ptl_cond = f"(port_to_lm_ts < {ts})"
        rec_ptl_cond = f"(port_to_lm_ts < {ts} AND port_to_lm_ts >= {ts} - INTERVAL 7 DAY)"
        rec_lm_tr_cond = f"(lm_tr_ts < {ts} AND lm_tr_ts >= {ts} - INTERVAL 7 DAY)"
        base_lm_cond = base_rem_cond
        rec_lm_cond = rec_rem_cond
        wfc_cond = base_rem_cond
        ptl_prefilter = f" OR port_to_lm_ts < {ts}" if not strict else ""
        prefilter = (
            f"((sign_time < {ts} OR wh_out_ts < {ts} OR sub_wh_ts < {ts} "
            f"OR pre_flt_ts < {ts} OR flt_ts < {ts} OR cust_ts < {ts}{ptl_prefilter} OR lm_tr_ts < {ts}) "
            f"AND (pay_time IS NULL OR CAST(pay_time AS DATE) != DATE '2026-08-31'))"
        )
    elif track == "F":
        # Full-label competition mirror: all orders paid before asof_ts have full observed labels.
        base_rem_cond = f"(pay_time < {ts})"
        rec_rem_cond = f"(pay_time < {ts} AND pay_time >= {ts} - INTERVAL 7 DAY)"
        base_wh_cond = base_rem_cond
        rec_wh_cond = rec_rem_cond
        base_sub_wh_cond = base_rem_cond
        base_pf_cond = base_rem_cond
        rec_pf_cond = rec_rem_cond
        base_flt_cond = base_rem_cond
        rec_cust_cond = rec_rem_cond
        base_ptl_cond = base_rem_cond
        rec_ptl_cond = rec_rem_cond
        rec_lm_tr_cond = rec_rem_cond
        base_lm_cond = base_rem_cond
        rec_lm_cond = rec_rem_cond
        wfc_cond = base_rem_cond
        prefilter = f"(pay_time < {ts} AND (pay_time IS NULL OR CAST(pay_time AS DATE) != DATE '2026-08-31'))"
    else:
        raise ValueError(f"Unknown track: {track}")

    delay_condition = f"AND plantakeoff_time < {ts}" if strict else ""
    wfc_condition = f"AND wait_for_collect_time < {ts}" if strict else ""
    if strict:
        if track != "S":
            raise ValueError("Strict event snapshots are reserved for Track S")
        prefilter = f"({prefilter}) AND issue_time < {ts} AND pay_time < {ts}"
        rec_cust_cond += f" AND arrive_time < {ts}"
    wfc_flag = f"CASE WHEN wait_for_collect_time < {ts} THEN wfc_flag ELSE 0 END" if strict else "wfc_flag"
    ptl_cnt_cols = (
        ""
        if strict
        else (
            f"        COUNT(*) FILTER (WHERE {base_ptl_cond} AND port_to_lm_h IS NOT NULL)::INTEGER AS cnt_ptl,\n"
            f"        COUNT(*) FILTER (WHERE {rec_ptl_cond} AND port_to_lm_h IS NOT NULL)::INTEGER AS cnt_ptl_rec7,\n"
        )
    )
    ptl_q_cols = (
        ""
        if strict
        else (
            f"        QUANTILE_CONT(port_to_lm_h, 0.50) FILTER (WHERE {base_ptl_cond} AND port_to_lm_h IS NOT NULL)::FLOAT AS ptl_p50,\n"
            f"        QUANTILE_CONT(port_to_lm_h, 0.90) FILTER (WHERE {base_ptl_cond} AND port_to_lm_h IS NOT NULL)::FLOAT AS ptl_p90,\n"
            f"        QUANTILE_CONT(port_to_lm_h, 0.90) FILTER (WHERE {rec_ptl_cond} AND port_to_lm_h IS NOT NULL)::FLOAT AS ptl_rec7_p90,\n"
        )
    )
    return f"""
    SELECT
        {ts} AS asof_ts,
        {key_col} AS grp_key,
        COUNT(*) FILTER (WHERE {base_rem_cond})::INTEGER AS cnt_base,
        COUNT(*) FILTER (WHERE {rec_rem_cond})::INTEGER AS cnt_rec7,
        COUNT(*) FILTER (WHERE {base_wh_cond} AND wh_h IS NOT NULL)::INTEGER AS cnt_wh,
        COUNT(*) FILTER (WHERE {rec_wh_cond} AND wh_h IS NOT NULL)::INTEGER AS cnt_wh_rec7,
        COUNT(*) FILTER (WHERE {base_sub_wh_cond} AND sub_wh_h IS NOT NULL)::INTEGER AS cnt_sub_wh,
        COUNT(*) FILTER (WHERE {base_pf_cond} AND pre_flt_h IS NOT NULL)::INTEGER AS cnt_pf,
        COUNT(*) FILTER (WHERE {rec_pf_cond} AND pre_flt_h IS NOT NULL)::INTEGER AS cnt_pf_rec7,
        COUNT(*) FILTER (WHERE {rec_pf_cond} AND flt_delay_h IS NOT NULL {delay_condition})::INTEGER AS cnt_fd_rec7,
        COUNT(*) FILTER (WHERE {base_flt_cond} AND flt_h IS NOT NULL)::INTEGER AS cnt_flt,
        COUNT(*) FILTER (WHERE {rec_cust_cond} AND cust_w_h IS NOT NULL)::INTEGER AS cnt_cust_rec7,
{ptl_cnt_cols}        COUNT(*) FILTER (WHERE {rec_lm_tr_cond} AND lm_tr_h IS NOT NULL)::INTEGER AS cnt_lm_tr_rec7,
        COUNT(*) FILTER (WHERE {base_lm_cond} AND lm_h IS NOT NULL)::INTEGER AS cnt_lm,
        COUNT(*) FILTER (WHERE {rec_lm_cond} AND lm_h IS NOT NULL)::INTEGER AS cnt_lm_rec7,
        COUNT(*) FILTER (WHERE {wfc_cond})::INTEGER AS cnt_wfc,
        COUNT(*) FILTER (WHERE {wfc_cond} AND wfc_wait_h IS NOT NULL {wfc_condition})::INTEGER AS cnt_wfc_wait,
        QUANTILE_CONT(remaining_hours, 0.50) FILTER (WHERE {base_rem_cond})::FLOAT AS rem_p50,
        QUANTILE_CONT(remaining_hours, 0.80) FILTER (WHERE {base_rem_cond})::FLOAT AS rem_p80,
        QUANTILE_CONT(remaining_hours, 0.90) FILTER (WHERE {base_rem_cond})::FLOAT AS rem_p90,
        QUANTILE_CONT(remaining_hours, 0.97) FILTER (WHERE {base_rem_cond})::FLOAT AS rem_p97,
        QUANTILE_CONT(remaining_hours, 0.50) FILTER (WHERE {rec_rem_cond})::FLOAT AS rem_rec7_p50,
        QUANTILE_CONT(remaining_hours, 0.90) FILTER (WHERE {rec_rem_cond})::FLOAT AS rem_rec7_p90,
        QUANTILE_CONT(remaining_hours, 0.97) FILTER (WHERE {rec_rem_cond})::FLOAT AS rem_rec7_p97,
        QUANTILE_CONT(wh_h, 0.50) FILTER (WHERE {base_wh_cond} AND wh_h IS NOT NULL)::FLOAT AS wh_p50,
        QUANTILE_CONT(wh_h, 0.90) FILTER (WHERE {base_wh_cond} AND wh_h IS NOT NULL)::FLOAT AS wh_p90,
        QUANTILE_CONT(wh_h, 0.90) FILTER (WHERE {rec_wh_cond} AND wh_h IS NOT NULL)::FLOAT AS wh_rec7_p90,
        QUANTILE_CONT(sub_wh_h, 0.50) FILTER (WHERE {base_sub_wh_cond} AND sub_wh_h IS NOT NULL)::FLOAT AS sub_wh_p50,
        QUANTILE_CONT(sub_wh_h, 0.90) FILTER (WHERE {base_sub_wh_cond} AND sub_wh_h IS NOT NULL)::FLOAT AS sub_wh_p90,
        QUANTILE_CONT(pre_flt_h, 0.90) FILTER (WHERE {base_pf_cond} AND pre_flt_h IS NOT NULL)::FLOAT AS pre_flt_p90,
        QUANTILE_CONT(pre_flt_h, 0.90) FILTER (WHERE {rec_pf_cond} AND pre_flt_h IS NOT NULL)::FLOAT AS pre_flt_rec7_p90,
        QUANTILE_CONT(flt_delay_h, 0.90) FILTER (WHERE {rec_pf_cond} AND flt_delay_h IS NOT NULL {delay_condition})::FLOAT AS flt_delay_rec7_p90,
        QUANTILE_CONT(flt_h, 0.50) FILTER (WHERE {base_flt_cond} AND flt_h IS NOT NULL)::FLOAT AS flt_p50,
        QUANTILE_CONT(cust_w_h, 0.90) FILTER (WHERE {rec_cust_cond} AND cust_w_h IS NOT NULL)::FLOAT AS cust_rec7_p90,
{ptl_q_cols}        QUANTILE_CONT(lm_tr_h, 0.90) FILTER (WHERE {rec_lm_tr_cond} AND lm_tr_h IS NOT NULL)::FLOAT AS lm_tr_rec7_p90,
        QUANTILE_CONT(lm_h, 0.50) FILTER (WHERE {base_lm_cond} AND lm_h IS NOT NULL)::FLOAT AS lm_p50,
        QUANTILE_CONT(lm_h, 0.90) FILTER (WHERE {base_lm_cond} AND lm_h IS NOT NULL)::FLOAT AS lm_p90,
        QUANTILE_CONT(lm_h, 0.90) FILTER (WHERE {rec_lm_cond} AND lm_h IS NOT NULL)::FLOAT AS lm_rec7_p90,
        AVG({wfc_flag}) FILTER (WHERE {wfc_cond})::FLOAT AS wfc_rate,
        QUANTILE_CONT(wfc_wait_h, 0.90) FILTER (WHERE {wfc_cond} AND wfc_wait_h IS NOT NULL {wfc_condition})::FLOAT AS wfc_wait_p90
    FROM stage_base
    WHERE {prefilter}
    GROUP BY {key_col}
    """


def _agg_city_sql(key_col: str, track: str, asof_ts: str) -> str:
    """Compact DuckDB aggregation SQL for lsp x state x city (lm_p90 & wfc_rate only)."""
    ts = f"TIMESTAMP '{asof_ts}'"
    if track == "S":
        base_cond = f"(sign_time < {ts} AND issue_time < {ts} - INTERVAL 14 DAY)"
        prefilter = f"(sign_time < {ts} AND issue_time < {ts} - INTERVAL 14 DAY AND (pay_time IS NULL OR CAST(pay_time AS DATE) != DATE '2026-08-31'))"
    elif track == "F":
        base_cond = f"(pay_time < {ts})"
        prefilter = f"(pay_time < {ts} AND (pay_time IS NULL OR CAST(pay_time AS DATE) != DATE '2026-08-31'))"
    else:
        raise ValueError(f"Unknown track: {track}")
    return f"""
    SELECT
        {ts} AS asof_ts,
        {key_col} AS grp_key,
        COUNT(*) FILTER (WHERE {base_cond} AND lm_h IS NOT NULL)::INTEGER AS cnt_lm,
        COUNT(*) FILTER (WHERE {base_cond})::INTEGER AS cnt_wfc,
        QUANTILE_CONT(lm_h, 0.90) FILTER (WHERE {base_cond} AND lm_h IS NOT NULL)::FLOAT AS lm_p90,
        AVG(wfc_flag) FILTER (WHERE {base_cond})::FLOAT AS wfc_rate
    FROM stage_base
    WHERE {prefilter}
    GROUP BY {key_col}
    """


def _build_daily_load_table(con: duckdb.DuckDBPyConnection, table_name: str, key_expr: str) -> None:
    """Build strictly-causal stationary daily rolling load & elapsed table across train U test.

    Safeguards:
    1. Strictly causal: row for issue_date = D uses ONLY orders with issue_date < D
       (3d = [D-3, D-1], 14d = [D-14, D-1]).
    2. Isolates 2026-08-31 ETL month-boundary truncation day (is_valid_day = 0).
    3. Stationary surge ratio = (3d daily avg) / (14d daily avg), clipped to [0.2, 5.0],
       requiring days_14d >= 4 and mean_14d >= 5.0.
    """
    con.execute(f"""
    CREATE OR REPLACE TABLE {table_name} AS
    WITH combined AS (
        SELECT CAST(issue_time AS DATE) AS issue_date, {key_expr} AS grp_key, elapsed_hours
        FROM raw.train
        WHERE issue_time IS NOT NULL
        UNION ALL
        SELECT CAST(issue_time AS DATE) AS issue_date, {key_expr} AS grp_key, elapsed_hours
        FROM raw.test
        WHERE issue_time IS NOT NULL
    ),
    daily AS (
        SELECT
            grp_key,
            issue_date,
            COUNT(*)::DOUBLE AS cnt,
            QUANTILE_CONT(elapsed_hours, 0.50)::FLOAT AS elap_p50,
            QUANTILE_CONT(elapsed_hours, 0.90)::FLOAT AS elap_p90
        FROM combined
        GROUP BY 1, 2
    ),
    all_dates AS (
        SELECT DISTINCT issue_date FROM combined
    ),
    all_keys AS (
        SELECT DISTINCT grp_key FROM daily
    ),
    grid AS (
        SELECT
            k.grp_key,
            d.issue_date,
            COALESCE(x.cnt, 0.0) AS cnt,
            CASE WHEN d.issue_date = DATE '2026-08-31' THEN 0 ELSE 1 END AS is_valid_day,
            x.elap_p50,
            x.elap_p90
        FROM all_keys k
        CROSS JOIN all_dates d
        LEFT JOIN daily x ON x.grp_key = k.grp_key AND x.issue_date = d.issue_date
    ),
    rolled AS (
        SELECT
            grp_key,
            issue_date,
            SUM(CASE WHEN is_valid_day = 1 THEN cnt ELSE 0 END) OVER (
                PARTITION BY grp_key ORDER BY issue_date
                RANGE BETWEEN INTERVAL 3 DAY PRECEDING AND INTERVAL 1 DAY PRECEDING
            ) AS sum_3d,
            SUM(is_valid_day) OVER (
                PARTITION BY grp_key ORDER BY issue_date
                RANGE BETWEEN INTERVAL 3 DAY PRECEDING AND INTERVAL 1 DAY PRECEDING
            ) AS days_3d,
            SUM(CASE WHEN is_valid_day = 1 THEN cnt ELSE 0 END) OVER (
                PARTITION BY grp_key ORDER BY issue_date
                RANGE BETWEEN INTERVAL 14 DAY PRECEDING AND INTERVAL 4 DAY PRECEDING
            ) AS sum_prev11,
            SUM(CASE WHEN is_valid_day = 1 AND cnt > 0 THEN 1 ELSE 0 END) OVER (
                PARTITION BY grp_key ORDER BY issue_date
                RANGE BETWEEN INTERVAL 14 DAY PRECEDING AND INTERVAL 4 DAY PRECEDING
            ) AS active_prev11,
            SUM(is_valid_day) OVER (
                PARTITION BY grp_key ORDER BY issue_date
                RANGE BETWEEN INTERVAL 14 DAY PRECEDING AND INTERVAL 4 DAY PRECEDING
            ) AS days_prev11,
            SUM(CASE WHEN is_valid_day = 1 THEN cnt ELSE 0 END) OVER (
                PARTITION BY grp_key ORDER BY issue_date
                RANGE BETWEEN INTERVAL 30 DAY PRECEDING AND INTERVAL 4 DAY PRECEDING
            ) AS sum_prev27,
            SUM(CASE WHEN is_valid_day = 1 AND cnt > 0 THEN 1 ELSE 0 END) OVER (
                PARTITION BY grp_key ORDER BY issue_date
                RANGE BETWEEN INTERVAL 30 DAY PRECEDING AND INTERVAL 4 DAY PRECEDING
            ) AS active_prev27,
            SUM(is_valid_day) OVER (
                PARTITION BY grp_key ORDER BY issue_date
                RANGE BETWEEN INTERVAL 30 DAY PRECEDING AND INTERVAL 4 DAY PRECEDING
            ) AS days_prev27,
            AVG(CASE WHEN is_valid_day = 1 THEN elap_p50 END) OVER (
                PARTITION BY grp_key ORDER BY issue_date
                RANGE BETWEEN INTERVAL 3 DAY PRECEDING AND INTERVAL 1 DAY PRECEDING
            ) AS elap_p50_3d,
            AVG(CASE WHEN is_valid_day = 1 THEN elap_p90 END) OVER (
                PARTITION BY grp_key ORDER BY issue_date
                RANGE BETWEEN INTERVAL 3 DAY PRECEDING AND INTERVAL 1 DAY PRECEDING
            ) AS elap_p90_3d
        FROM grid
    )
    SELECT
        grp_key,
        issue_date,
        (CASE WHEN days_3d > 0 THEN sum_3d / days_3d ELSE NULL END)::FLOAT AS vol_3d,
        -- Guard against new-channel launch artifacts (e.g. CH_0053/0051): require >=5 active baseline days
        (CASE
            WHEN days_3d > 0 AND active_prev11 >= 5 AND days_prev11 > 0 AND (sum_prev11 / days_prev11) >= 5.0
            THEN LEAST(GREATEST((sum_3d / days_3d) / (sum_prev11 / days_prev11), 0.2), 5.0)
            ELSE NULL
        END)::FLOAT AS load_ratio_3_14,
        -- Persistent congestion ratio (3d vs prior 27d), catches 2-week sustained EA_0001 overload!
        (CASE
            WHEN days_3d > 0 AND active_prev27 >= 7 AND days_prev27 > 0 AND (sum_prev27 / days_prev27) >= 5.0
            THEN LEAST(GREATEST((sum_3d / days_3d) / (sum_prev27 / days_prev27), 0.2), 5.0)
            ELSE NULL
        END)::FLOAT AS load_ratio_3_30,
        elap_p50_3d::FLOAT AS elap_p50_3d,
        elap_p90_3d::FLOAT AS elap_p90_3d
    FROM rolled
    """
    )


def _build_postcode_rate_table(con: duckdb.DuckDBPyConnection, freeze_dates=(), history_end=None) -> None:
    """Build strictly-causal stationary 14d postcode daily arrival rate table (train U test).

    Only stores (shpp_post_no, issue_date) pairs whose prior 14d count > 0 (so singletons
    automatically LEFT JOIN to 0.0, keeping the cache compact and scale-invariant across
    early August, September, and test!).
    """
    test_input = """
        UNION ALL
        SELECT shpp_post_no, CAST(issue_time AS DATE) AS issue_date
        FROM raw.test WHERE shpp_post_no IS NOT NULL AND issue_time IS NOT NULL
    """ if not freeze_dates else ""
    history_limit = f"AND issue_time < TIMESTAMP '{pd.Timestamp(history_end)}'" if history_end is not None else ""
    query_days = "SELECT shpp_post_no, issue_date FROM daily"
    if freeze_dates:
        dates = ", ".join(f"(DATE '{pd.Timestamp(date).date()}')" for date in freeze_dates)
        query_days += f"""
        UNION
        SELECT DISTINCT shpp_post_no, freeze_on
        FROM daily JOIN (VALUES {dates}) AS dates(freeze_on)
          ON issue_date BETWEEN freeze_on - 14 AND freeze_on - 1
        """
    else:
        query_days += " WHERE shpp_post_no IN (SELECT shpp_post_no FROM daily GROUP BY 1 HAVING SUM(cnt) >= 2)"
    con.execute(f"""
    CREATE OR REPLACE TABLE pc_rate_14d AS
    WITH combined AS (
        SELECT shpp_post_no, CAST(issue_time AS DATE) AS issue_date
        FROM raw.train WHERE shpp_post_no IS NOT NULL AND issue_time IS NOT NULL {history_limit}
        {test_input}
    ),
    daily AS (
        SELECT shpp_post_no, issue_date, COUNT(*)::DOUBLE AS cnt
        FROM combined
        GROUP BY 1, 2
    ),
    query_days AS (
        {query_days}
    ),
    filtered AS (
        SELECT q.shpp_post_no, q.issue_date,
               CASE WHEN q.issue_date = DATE '2026-08-31' THEN 0.0 ELSE COALESCE(d.cnt, 0.0) END AS cnt_valid
        FROM query_days q LEFT JOIN daily d USING (shpp_post_no, issue_date)
    ),
    rolled AS (
        SELECT
            shpp_post_no,
            issue_date,
            COALESCE(SUM(cnt_valid) OVER (
                PARTITION BY shpp_post_no ORDER BY issue_date
                RANGE BETWEEN INTERVAL 14 DAY PRECEDING AND INTERVAL 1 DAY PRECEDING
            ), 0.0) AS prior_14d_cnt,
            LEAST(14.0, GREATEST(1.0, (issue_date - DATE '2026-08-01')::DOUBLE
                - CASE WHEN issue_date > DATE '2026-08-31' AND issue_date <= DATE '2026-09-14' THEN 1.0 ELSE 0.0 END
            )) AS eff_days
        FROM filtered
    )
    SELECT
        shpp_post_no,
        issue_date,
        LN(1.0 + 14.0 * prior_14d_cnt / eff_days)::FLOAT AS pc_rate_14d
    FROM rolled
    WHERE prior_14d_cnt > 0
    """)


def ensure_feature_cache(force_rebuild: bool = False) -> Path:
    """Build cache/v2_features.duckdb once (idempotent with V2.1 version check)."""
    V2_DIR.mkdir(parents=True, exist_ok=True)
    if FEAT_DB.exists() and not force_rebuild:
        con = duckdb.connect(str(FEAT_DB), read_only=True)
        try:
            tables = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
            if "v2_cache_meta" in tables:
                ver = con.execute("SELECT version FROM v2_cache_meta LIMIT 1").fetchone()
                if ver and ver[0] == CACHE_SCHEMA_VERSION:
                    return FEAT_DB
        finally:
            con.close()

    if FEAT_DB.exists():
        FEAT_DB.unlink()

    t0 = time.time()
    print(f"[V2.1 cache] Building strictly-causal feature cache ({CACHE_SCHEMA_VERSION}) at {FEAT_DB} ...")
    con = duckdb.connect(str(FEAT_DB))
    try:
        con.execute("SET threads TO 16")
        con.execute("SET memory_limit = '6GB'")
        con.execute(f"ATTACH '{RAW_DB.as_posix()}' AS raw (READ_ONLY)")

        print("  [1/4] Materializing slim V2.1 43-node stage table...")
        con.execute(f"CREATE TEMP TABLE stage_base AS {STAGE_BASE_CTE_SQL.replace('FROM train', 'FROM raw.train')}")

        granularities = [
            ("ch", "COALESCE(shpp_chnl, '__NA__')"),
            ("route", "route_key"),
            ("route_c", "route_coarse"),
            ("air_pair", "air_pair_key"),
            ("ap_st", "ap_state_key"),
            ("lsp_ap_st", "lsp_ap_state_key"),
            ("lsp_ap", "lsp_ap_key"),
            ("lsp_st", "lsp_state_key"),
            ("lsp", "COALESCE(lgs_company_nm, '__NA__')"),
        ]

        print(f"  [2/4] Computing {len(SNAPSHOT_DATES)} causal snapshots x 2 tracks x {len(granularities)} granularities...")
        for track in ("S", "F"):
            t_track = time.time()
            for gname, gcol in granularities:
                tname = f"snap_{track.lower()}_{gname}"
                first = True
                for asof in SNAPSHOT_DATES:
                    sql = _agg_sql(gcol, track, asof)
                    if first:
                        con.execute(f"CREATE TABLE {tname} AS {sql}")
                        first = False
                    else:
                        con.execute(f"INSERT INTO {tname} {sql}")
            tname_city = f"snap_{track.lower()}_lsp_st_city"
            first = True
            for asof in SNAPSHOT_DATES:
                sql_c = _agg_city_sql("lsp_state_city_key", track, asof)
                if first:
                    con.execute(f"CREATE TABLE {tname_city} AS {sql_c}")
                    first = False
                else:
                    con.execute(f"INSERT INTO {tname_city} {sql_c}")
            print(f"    Track {track} snapshots done in {time.time() - t_track:.1f}s")

        con.execute("DROP TABLE stage_base")

        print("  [3/4] Computing strictly-causal stationary E3 load tables...")
        _build_daily_load_table(con, "load_ch", "COALESCE(shpp_chnl, '__NA__')")
        _build_daily_load_table(con, "load_la", LSP_AP_KEY_SQL)
        _build_daily_load_table(con, "load_ap", "COALESCE(end_airport_cd, '__NO_AP__')")
        _build_daily_load_table(con, "load_wh", "COALESCE(stk_cate_tp_nm, '__NA__')")
        _build_daily_load_table(con, "load_lsp", "COALESCE(lgs_company_nm, '__NA__')")
        _build_daily_load_table(con, "load_glob", "'__ALL__'")

        print("  [4/4] Computing stationary 14d causal postcode rate table...")
        _build_postcode_rate_table(con)

        con.execute(f"CREATE TABLE v2_cache_meta AS SELECT '{CACHE_SCHEMA_VERSION}' AS version")
        print(f"[V2.1 cache] Finished in {time.time() - t0:.1f}s")
    finally:
        con.close()
    return FEAT_DB


def build_strict_e2_cache(destination, snapshot_dates, history_end, threads=8):
    """Build an isolated cache for the registered, event-time Track S comparison."""
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    snapshot_dates = sorted({str(pd.Timestamp(date)) for date in snapshot_dates})
    con = duckdb.connect(str(destination))
    try:
        con.execute(f"SET threads TO {int(threads)}")
        con.execute("SET memory_limit = '6GB'")
        con.execute(f"ATTACH '{RAW_DB.as_posix()}' AS raw (READ_ONLY)")
        history_limit = f" WHERE issue_time < TIMESTAMP '{pd.Timestamp(history_end)}'"
        stage_sql = STAGE_BASE_CTE_SQL.replace(
            "FROM train", ", plantakeoff_time, arrive_time, wait_for_collect_time FROM raw.train" + history_limit
        )
        con.execute("CREATE TEMP TABLE stage_base AS " + stage_sql)
        group_keys = [
            ("ch", "COALESCE(shpp_chnl, '__NA__')"), ("route", "route_key"),
            ("route_c", "route_coarse"), ("air_pair", "air_pair_key"), ("ap_st", "ap_state_key"),
            ("lsp_ap_st", "lsp_ap_state_key"), ("lsp_ap", "lsp_ap_key"),
            ("lsp_st", "lsp_state_key"), ("lsp", "COALESCE(lgs_company_nm, '__NA__')"),
        ]
        for name, key in group_keys:
            for index, date in enumerate(snapshot_dates):
                prefix = "CREATE TABLE snap_s_" + name + " AS " if index == 0 else "INSERT INTO snap_s_" + name + " "
                con.execute(prefix + _agg_sql(key, "S", date, strict=True))
        _build_postcode_rate_table(con, snapshot_dates, history_end)
        con.execute("CHECKPOINT")
    finally:
        con.close()


def _asof_case_sql(date_col: str, fixed_asof: Optional[str]) -> str:
    """Map each row's date column to the latest strictly-causal snapshot <= date 00:00:00."""
    if fixed_asof is not None:
        return f"TIMESTAMP '{fixed_asof}'"
    lines = ["CASE"]
    for dt in reversed(SNAPSHOT_DATES):
        lines.append(f"    WHEN {date_col} >= TIMESTAMP '{dt}' THEN TIMESTAMP '{dt}'")
    lines.append("    ELSE NULL")
    lines.append("END")
    return "\n".join(lines)


def _blend_sql(
    fine_expr: str,
    fb1: str,
    fb2: Optional[str] = None,
    fb3: Optional[str] = None,
    cnt_col: str = "sc.cnt_base",
    m: float = 45.0,
) -> str:
    """Empirical-Bayes cold-start fallback: fine -> fb1 (-> fb2 -> fb3) with quantile-specific prior m."""
    fb_parts = [p for p in (fb1, fb2, fb3) if p is not None]
    rt_fb = fb_parts[0] if len(fb_parts) == 1 else f"COALESCE({', '.join(fb_parts)})"
    return (
        f"CASE "
        f"WHEN {fine_expr} IS NULL OR COALESCE({cnt_col}, 0) = 0 THEN {rt_fb} "
        f"WHEN {rt_fb} IS NULL THEN {fine_expr} "
        f"ELSE ((COALESCE({cnt_col}, 0)::DOUBLE * {fine_expr} + {float(m)} * {rt_fb}) / (COALESCE({cnt_col}, 0)::DOUBLE + {float(m)}))::FLOAT "
        f"END"
    )


def fetch_dataset(
    source_table: str,
    where_sql: str,
    track: str,
    feature_tier: str,
    fixed_asof: Optional[str] = None,
    include_target: bool = True,
    smooth_mode: str = "stratified",
    strict_cache: Optional[Path] = None,
    threads: int = 16,
    use_port_to_lm: bool = False,
    use_city_stats: bool = False,
) -> pd.DataFrame:
    """Query DuckDB for cleaned V2.1 E1 / E2 / E3 features in memory-efficient float32/int32.

    Args:
        smooth_mode: 'stratified' (P50=20, P80=30, P90=45, P97=100) or 'uniform' (all 100).
    """
    if strict_cache is None:
        ensure_feature_cache(force_rebuild=False)
    elif track != "S" or feature_tier != "E2" or include_target:
        raise ValueError("Strict comparison features require unlabeled Track S / E2 inputs")
    if smooth_mode not in SMOOTH_PRESETS:
        raise ValueError(f"Unknown smooth_mode={smooth_mode}; expected one of {list(SMOOTH_PRESETS)}")
    sm = SMOOTH_PRESETS[smooth_mode]
    m50, m80, m90, m97, m_rate, m_wait = sm["p50"], sm["p80"], sm["p90"], sm["p97"], sm["rate"], sm["wait"]

    t_prefix = f"feat.snap_{track.lower()}"
    time_anchor = "issue_time" if track == "S" else "pay_time"
    asof_expr = _asof_case_sql(time_anchor, fixed_asof)

    target_cols = (
        "sign_time, y_total_hours::FLOAT AS y_total_hours, remaining_hours::FLOAT AS remaining_hours,"
        if include_target
        else ""
    )

    base_cte = f"""
    WITH base AS (
        SELECT
            pkg_no,
            shpp_post_no,
            pay_time,
            issue_time,
            CAST(issue_time AS DATE) AS issue_date,
            {asof_expr} AS asof_ts,
            {target_cols}
            COALESCE(lgs_company_nm, '__MISSING__') AS lgs_company_nm,
            COALESCE(shpp_chnl, '__MISSING__') AS shpp_chnl,
            COALESCE(mode_category, '__MISSING__') AS mode_category,
            COALESCE(business_tp, '__MISSING__') AS business_tp,
            COALESCE(operation_type, '__MISSING__') AS operation_type,
            COALESCE(stk_cate_tp_nm, '__MISSING__') AS stk_cate_tp_nm,
            COALESCE(combine_flag, '__MISSING__') AS combine_flag,
            COALESCE(combine_type, '__MISSING__') AS combine_type,
            COALESCE(start_airport_cd, '__MISSING__') AS start_airport_cd,
            COALESCE(end_airport_cd, '__MISSING__') AS end_airport_cd,
            COALESCE(route_cat, '__MISSING__') AS route_cat,
            COALESCE(sale_area, '__MISSING__') AS sale_area,
            COALESCE(send_country_nm, '__MISSING__') AS send_country_nm,
            COALESCE(shpp_prvn_nm, '__MISSING__') AS shpp_prvn_nm,
            COALESCE(shpp_city_nm, '__MISSING__') AS shpp_city_nm,
            {ROUTE_KEY_SQL} AS route_key,
            {ROUTE_COARSE_SQL} AS route_coarse,
            {AIR_PAIR_KEY_SQL} AS air_pair_key,
            {AP_STATE_KEY_SQL} AS ap_state_key,
            {LSP_AP_STATE_KEY_SQL} AS lsp_ap_state_key,
            {LSP_AP_KEY_SQL} AS lsp_ap_key,
            {LSP_STATE_KEY_SQL} AS lsp_state_key,
            {LSP_STATE_CITY_KEY_SQL} AS lsp_state_city_key,
            COALESCE(pkg_goods_cnt, 1)::FLOAT AS pkg_goods_cnt,
            LN(1.0 + GREATEST(COALESCE(pkg_goods_cnt, 1), 0))::FLOAT AS log_pkg_goods_cnt,
            ({WEIGHT_CLEAN_SQL})::FLOAT AS weight_clean,
            ({UNIT_WEIGHT_CLEAN_SQL})::FLOAT AS unit_weight_clean,
            ({WEIGHT_IS_OUTLIER_SQL})::FLOAT AS weight_is_outlier,
            elapsed_hours::FLOAT AS elapsed_hours,
            LN(1.0 + GREATEST(COALESCE(elapsed_hours, 0.0), 0.0))::FLOAT AS log_elapsed_hours,
            (CASE WHEN business_tp = 'BT_0001' THEN elapsed_hours ELSE NULL END)::FLOAT AS bt1_elapsed_hours,
            EXTRACT(DOW FROM pay_time)::FLOAT AS pay_dow,
            EXTRACT(HOUR FROM pay_time)::FLOAT AS pay_hour,
            EXTRACT(DOW FROM issue_time)::FLOAT AS issue_dow,
            EXTRACT(HOUR FROM issue_time)::FLOAT AS issue_hour,
            SIN(2.0 * PI() * EXTRACT(HOUR FROM issue_time) / 24.0)::FLOAT AS issue_hour_sin,
            COS(2.0 * PI() * EXTRACT(HOUR FROM issue_time) / 24.0)::FLOAT AS issue_hour_cos,
            (CASE WHEN EXTRACT(HOUR FROM issue_time) >= 6 THEN 1.0 ELSE 0.0 END)::FLOAT AS is_after_06_issue,
            (CASE WHEN EXTRACT(DOW FROM issue_time) IN (0, 6) THEN 1.0 ELSE 0.0 END)::FLOAT AS is_weekend_issue,
            (CASE WHEN combine_flag = 'CF_0001' THEN 1.0 ELSE 0.0 END)::FLOAT AS is_combine
        FROM raw.{source_table}
        WHERE {where_sql}
    )
    """

    select_parts = [
        "b.pkg_no",
        "b.pay_time",
        "b.issue_time",
        "b.lgs_company_nm",
        "b.shpp_chnl",
        "b.mode_category",
        "b.business_tp",
        "b.operation_type",
        "b.stk_cate_tp_nm",
        "b.combine_flag",
        "b.combine_type",
        "b.start_airport_cd",
        "b.end_airport_cd",
        "b.route_cat",
        "b.sale_area",
        "b.send_country_nm",
        "b.shpp_prvn_nm",
        "b.shpp_city_nm",
        "b.route_key",
        "b.air_pair_key",
        "b.ap_state_key",
        "b.pkg_goods_cnt",
        "b.log_pkg_goods_cnt",
        "b.weight_clean",
        "b.unit_weight_clean",
        "b.weight_is_outlier",
        "b.elapsed_hours",
        "b.log_elapsed_hours",
        "b.bt1_elapsed_hours",
        "b.pay_dow",
        "b.pay_hour",
        "b.issue_dow",
        "b.issue_hour",
        "b.issue_hour_sin",
        "b.issue_hour_cos",
        "b.is_after_06_issue",
        "b.is_weekend_issue",
        "b.is_combine",
        "COALESCE(pcr.pc_rate_14d, 0.0)::FLOAT AS pc_rate_14d",
    ]
    if include_target:
        select_parts.extend(["b.sign_time", "b.y_total_hours", "b.remaining_hours"])

    postcode_day = "CAST(b.asof_ts AS DATE)" if strict_cache is not None and fixed_asof else "b.issue_date"
    joins: List[str] = [
        f"LEFT JOIN feat.pc_rate_14d pcr ON pcr.shpp_post_no = b.shpp_post_no AND pcr.issue_date = {postcode_day}",
    ]

    if feature_tier in ("E2", "E3", "E3_LITE", "E4"):
        joins.extend([
            f"LEFT JOIN {t_prefix}_ch sc ON sc.asof_ts = b.asof_ts AND sc.grp_key = COALESCE(NULLIF(b.shpp_chnl, '__MISSING__'), '__NA__')",
            f"LEFT JOIN {t_prefix}_route sr ON sr.asof_ts = b.asof_ts AND sr.grp_key = b.route_key",
            f"LEFT JOIN {t_prefix}_route_c src ON src.asof_ts = b.asof_ts AND src.grp_key = b.route_coarse",
            f"LEFT JOIN {t_prefix}_air_pair sap ON sap.asof_ts = b.asof_ts AND sap.grp_key = b.air_pair_key",
            f"LEFT JOIN {t_prefix}_ap_st saps ON saps.asof_ts = b.asof_ts AND saps.grp_key = b.ap_state_key",
            f"LEFT JOIN {t_prefix}_lsp_ap_st slas ON slas.asof_ts = b.asof_ts AND slas.grp_key = b.lsp_ap_state_key",
            f"LEFT JOIN {t_prefix}_lsp_ap sla ON sla.asof_ts = b.asof_ts AND sla.grp_key = b.lsp_ap_key",
            f"LEFT JOIN {t_prefix}_lsp_st sls ON sls.asof_ts = b.asof_ts AND sls.grp_key = b.lsp_state_key",
            f"LEFT JOIN {t_prefix}_lsp sl ON sl.asof_ts = b.asof_ts AND sl.grp_key = COALESCE(NULLIF(b.lgs_company_nm, '__MISSING__'), '__NA__')",
        ])

        # Channel -> physical route -> coarse route (-> lsp only as last resort),
        # using EACH stage's own non-null completion count & quantile-stratified prior m_q!
        ch_rem_p90 = _blend_sql("sc.rem_p90", "sr.rem_p90", "src.rem_p90", "sl.rem_p90", cnt_col="sc.cnt_base", m=m90)
        ch_rem_p97 = _blend_sql("sc.rem_p97", "sr.rem_p97", "src.rem_p97", "sl.rem_p97", cnt_col="sc.cnt_base", m=m97)
        ch_rec_p90 = _blend_sql("sc.rem_rec7_p90", "sr.rem_rec7_p90", "src.rem_rec7_p90", "sl.rem_rec7_p90", cnt_col="sc.cnt_rec7", m=m90)
        ch_rec_p97 = _blend_sql("sc.rem_rec7_p97", "sr.rem_rec7_p97", "src.rem_rec7_p97", "sl.rem_rec7_p97", cnt_col="sc.cnt_rec7", m=m97)

        ch_wh_p90 = _blend_sql("sc.wh_p90", "sr.wh_p90", "src.wh_p90", cnt_col="sc.cnt_wh", m=m90)
        ch_wh_rec = _blend_sql("sc.wh_rec7_p90", "sr.wh_rec7_p90", "src.wh_rec7_p90", cnt_col="sc.cnt_wh_rec7", m=m90)

        ch_pf_p90 = _blend_sql("sc.pre_flt_p90", "sr.pre_flt_p90", "src.pre_flt_p90", cnt_col="sc.cnt_pf", m=m90)
        ch_pf_rec = _blend_sql("sc.pre_flt_rec7_p90", "sr.pre_flt_rec7_p90", "src.pre_flt_rec7_p90", cnt_col="sc.cnt_pf_rec7", m=m90)

        ch_lm_p90 = _blend_sql("sc.lm_p90", "sr.lm_p90", "src.lm_p90", "sl.lm_p90", cnt_col="sc.cnt_lm", m=m90)
        ch_lm_rec = _blend_sql("sc.lm_rec7_p90", "sr.lm_rec7_p90", "src.lm_rec7_p90", "sl.lm_rec7_p90", cnt_col="sc.cnt_lm_rec7", m=m90)

        # Air corridor (start_airport x end_airport) -> physical route
        air_rem_p50 = _blend_sql("sap.rem_p50", "sr.rem_p50", "src.rem_p50", cnt_col="sap.cnt_base", m=m50)
        air_rem_p90 = _blend_sql("sap.rem_p90", "sr.rem_p90", "src.rem_p90", cnt_col="sap.cnt_base", m=m90)
        air_rem_p97 = _blend_sql("sap.rem_p97", "sr.rem_p97", "src.rem_p97", cnt_col="sap.cnt_base", m=m97)
        air_pf_p90 = _blend_sql("sap.pre_flt_p90", "sr.pre_flt_p90", cnt_col="sap.cnt_pf", m=m90)
        air_pf_rec90 = _blend_sql("sap.pre_flt_rec7_p90", "sr.pre_flt_rec7_p90", cnt_col="sap.cnt_pf_rec7", m=m90)
        air_fd_rec90 = _blend_sql("sap.flt_delay_rec7_p90", "sr.flt_delay_rec7_p90", cnt_col="sap.cnt_fd_rec7", m=m90)
        air_flt_p50 = _blend_sql("sap.flt_p50", "sr.flt_p50", cnt_col="sap.cnt_flt", m=m50)

        # Provider x end_airport x state -> end_airport x state (US physical distance!) -> provider x state -> provider
        las_rem_p50 = _blend_sql("slas.rem_p50", "saps.rem_p50", "sls.rem_p50", "sl.rem_p50", cnt_col="slas.cnt_base", m=m50)
        las_rem_p90 = _blend_sql("slas.rem_p90", "saps.rem_p90", "sls.rem_p90", "sl.rem_p90", cnt_col="slas.cnt_base", m=m90)
        las_rem_p97 = _blend_sql("slas.rem_p97", "saps.rem_p97", "sls.rem_p97", "sl.rem_p97", cnt_col="slas.cnt_base", m=m97)
        las_lm_p50 = _blend_sql("slas.lm_p50", "saps.lm_p50", "sls.lm_p50", "sl.lm_p50", cnt_col="slas.cnt_lm", m=m50)
        las_lm_p90 = _blend_sql("slas.lm_p90", "saps.lm_p90", "sls.lm_p90", "sl.lm_p90", cnt_col="slas.cnt_lm", m=m90)
        las_lm_rec90 = _blend_sql("slas.lm_rec7_p90", "saps.lm_rec7_p90", "sls.lm_rec7_p90", "sl.lm_rec7_p90", cnt_col="slas.cnt_lm_rec7", m=m90)
        las_lm_tr_rec90 = _blend_sql("slas.lm_tr_rec7_p90", "saps.lm_tr_rec7_p90", "sls.lm_tr_rec7_p90", "sl.lm_tr_rec7_p90", cnt_col="slas.cnt_lm_tr_rec7", m=m90)

        # Provider x Airport -> physical route -> coarse route -> Provider
        # (Protects cold-start LSP_0001 x EA_0002 from falling back to heterogeneous old 3P LSP_0001!)
        la_rem_p90 = _blend_sql("sla.rem_p90", "sr.rem_p90", "src.rem_p90", "sl.rem_p90", cnt_col="sla.cnt_base", m=m90)
        la_rem_rec90 = _blend_sql("sla.rem_rec7_p90", "sr.rem_rec7_p90", "src.rem_rec7_p90", "sl.rem_rec7_p90", cnt_col="sla.cnt_rec7", m=m90)
        la_rem_rec97 = _blend_sql("sla.rem_rec7_p97", "sr.rem_rec7_p97", "src.rem_rec7_p97", "sl.rem_rec7_p97", cnt_col="sla.cnt_rec7", m=m97)
        la_lm_p90 = _blend_sql("sla.lm_p90", "sr.lm_p90", "src.lm_p90", "sl.lm_p90", cnt_col="sla.cnt_lm", m=m90)
        la_lm_rec90 = _blend_sql("sla.lm_rec7_p90", "sr.lm_rec7_p90", "src.lm_rec7_p90", "sl.lm_rec7_p90", cnt_col="sla.cnt_lm_rec7", m=m90)
        la_pf_rec90 = _blend_sql("sla.pre_flt_rec7_p90", "sr.pre_flt_rec7_p90", "sl.pre_flt_rec7_p90", cnt_col="sla.cnt_pf_rec7", m=m90)
        la_fd_rec90 = _blend_sql("sla.flt_delay_rec7_p90", "sr.flt_delay_rec7_p90", "sl.flt_delay_rec7_p90", cnt_col="sla.cnt_fd_rec7", m=m90)

        # Provider x State -> Provider
        ls_rem_p90 = _blend_sql("sls.rem_p90", "sl.rem_p90", cnt_col="sls.cnt_base", m=m90)
        ls_rem_p97 = _blend_sql("sls.rem_p97", "sl.rem_p97", cnt_col="sls.cnt_base", m=m97)
        ls_rem_rec90 = _blend_sql("sls.rem_rec7_p90", "sl.rem_rec7_p90", cnt_col="sls.cnt_rec7", m=m90)
        ls_lm_p90 = _blend_sql("sls.lm_p90", "sl.lm_p90", cnt_col="sls.cnt_lm", m=m90)
        ls_lm_rec90 = _blend_sql("sls.lm_rec7_p90", "sl.lm_rec7_p90", cnt_col="sls.cnt_lm_rec7", m=m90)
        ls_lm_tr_rec90 = _blend_sql("sls.lm_tr_rec7_p90", "sl.lm_tr_rec7_p90", cnt_col="sls.cnt_lm_tr_rec7", m=m90)
        ls_wfc_rate = _blend_sql("sls.wfc_rate", "sl.wfc_rate", cnt_col="sls.cnt_wfc", m=m_rate)
        ls_wfc_wait = _blend_sql("sls.wfc_wait_p90", "sl.wfc_wait_p90", cnt_col="sls.cnt_wfc_wait", m=m_wait)

        select_parts.extend([
            "COALESCE(sc.cnt_base, 0)::FLOAT AS ch_hist_cnt",
            f"{_blend_sql('sc.rem_p50', 'sr.rem_p50', 'src.rem_p50', 'sl.rem_p50', cnt_col='sc.cnt_base', m=m50)} AS ch_eff_rem_p50",
            f"{_blend_sql('sc.rem_p80', 'sr.rem_p80', 'src.rem_p80', 'sl.rem_p80', cnt_col='sc.cnt_base', m=m80)} AS ch_eff_rem_p80",
            f"{ch_rem_p90} AS ch_eff_rem_p90",
            f"{ch_rem_p97} AS ch_eff_rem_p97",
            f"{_blend_sql('sc.rem_rec7_p50', 'sr.rem_rec7_p50', 'src.rem_rec7_p50', 'sl.rem_rec7_p50', cnt_col='sc.cnt_rec7', m=m50)} AS ch_eff_rem_rec7_p50",
            f"{ch_rec_p90} AS ch_eff_rem_rec7_p90",
            f"{ch_rec_p97} AS ch_eff_rem_rec7_p97",
            f"COALESCE(GREATEST(({ch_rec_p90}), 0.5 * ({ch_rec_p90}) + 0.5 * ({ch_rem_p90})), ({ch_rem_p90}), ({ch_rec_p90}))::FLOAT AS ch_eff_rem_safe_p90",
            f"COALESCE(GREATEST(({ch_rec_p97}), 0.5 * ({ch_rec_p97}) + 0.5 * ({ch_rem_p97})), ({ch_rem_p97}), ({ch_rec_p97}))::FLOAT AS ch_eff_rem_safe_p97",
            f"(({ch_rec_p90}) - ({ch_rem_p90}))::FLOAT AS ch_eff_rem_drift_p90",
            f"(({ch_rec_p97}) - ({ch_rem_p97}))::FLOAT AS ch_eff_rem_drift_p97",
            f"{_blend_sql('sc.wh_p50', 'sr.wh_p50', 'src.wh_p50', cnt_col='sc.cnt_wh', m=m50)} AS ch_eff_wh_p50",
            f"{ch_wh_rec} AS ch_eff_wh_rec7_p90",
            f"(({ch_wh_rec}) - ({ch_wh_p90}))::FLOAT AS ch_eff_wh_drift_p90",
            f"{_blend_sql('sc.sub_wh_p50', 'sr.sub_wh_p50', 'src.sub_wh_p50', cnt_col='sc.cnt_sub_wh', m=m50)} AS ch_eff_sub_wh_p50",
            f"{_blend_sql('sc.sub_wh_p90', 'sr.sub_wh_p90', 'src.sub_wh_p90', cnt_col='sc.cnt_sub_wh', m=m90)} AS ch_eff_sub_wh_p90",
            f"{ch_pf_p90} AS ch_eff_pre_flt_p90",
            f"{ch_pf_rec} AS ch_eff_pre_flt_rec7_p90",
            f"(({ch_pf_rec}) - ({ch_pf_p90}))::FLOAT AS ch_eff_pre_flt_drift_p90",
            f"{_blend_sql('sc.flt_delay_rec7_p90', 'sr.flt_delay_rec7_p90', 'src.flt_delay_rec7_p90', cnt_col='sc.cnt_fd_rec7', m=m90)} AS ch_eff_flt_delay_rec7_p90",
            f"{_blend_sql('sc.flt_p50', 'sr.flt_p50', 'src.flt_p50', cnt_col='sc.cnt_flt', m=m50)} AS ch_eff_flt_p50",
            f"{_blend_sql('sc.cust_rec7_p90', 'sr.cust_rec7_p90', 'src.cust_rec7_p90', cnt_col='sc.cnt_cust_rec7', m=m90)} AS ch_eff_cust_rec7_p90",
            f"{_blend_sql('sc.lm_tr_rec7_p90', 'sr.lm_tr_rec7_p90', 'src.lm_tr_rec7_p90', 'sl.lm_tr_rec7_p90', cnt_col='sc.cnt_lm_tr_rec7', m=m90)} AS ch_eff_lm_tr_rec7_p90",
            f"{_blend_sql('sc.lm_p50', 'sr.lm_p50', 'src.lm_p50', 'sl.lm_p50', cnt_col='sc.cnt_lm', m=m50)} AS ch_eff_lm_p50",
            f"{ch_lm_p90} AS ch_eff_lm_p90",
            f"{ch_lm_rec} AS ch_eff_lm_rec7_p90",
            f"(({ch_lm_rec}) - ({ch_lm_p90}))::FLOAT AS ch_eff_lm_drift_p90",
            f"{_blend_sql('sc.wfc_rate', 'sr.wfc_rate', 'src.wfc_rate', 'sl.wfc_rate', cnt_col='sc.cnt_wfc', m=m_rate)} AS ch_eff_wfc_rate",
            f"{_blend_sql('sc.wfc_wait_p90', 'sr.wfc_wait_p90', 'src.wfc_wait_p90', 'sl.wfc_wait_p90', cnt_col='sc.cnt_wfc_wait', m=m_wait)} AS ch_eff_wfc_wait_p90",
            "COALESCE(sr.rem_p50, src.rem_p50)::FLOAT AS rt_rem_p50",
            "COALESCE(sr.rem_p90, src.rem_p90)::FLOAT AS rt_rem_p90",
            "COALESCE(sr.rem_p97, src.rem_p97)::FLOAT AS rt_rem_p97",
            "COALESCE(sr.rem_rec7_p90, src.rem_rec7_p90)::FLOAT AS rt_rem_rec7_p90",
            "COALESCE(sr.pre_flt_rec7_p90, src.pre_flt_rec7_p90)::FLOAT AS rt_pre_flt_rec7_p90",
            "COALESCE(sr.lm_rec7_p90, src.lm_rec7_p90)::FLOAT AS rt_lm_rec7_p90",
            f"{air_rem_p50} AS air_eff_rem_p50",
            f"{air_rem_p90} AS air_eff_rem_p90",
            f"{air_rem_p97} AS air_eff_rem_p97",
            f"{air_pf_p90} AS air_eff_pre_flt_p90",
            f"{air_pf_rec90} AS air_eff_pre_flt_rec7_p90",
            f"{air_fd_rec90} AS air_eff_flt_delay_rec7_p90",
            f"{air_flt_p50} AS air_eff_flt_p50",
            f"{las_rem_p50} AS las_eff_rem_p50",
            f"{las_rem_p90} AS las_eff_rem_p90",
            f"{las_rem_p97} AS las_eff_rem_p97",
            f"{las_lm_p50} AS las_eff_lm_p50",
            f"{las_lm_p90} AS las_eff_lm_p90",
            f"{las_lm_rec90} AS las_eff_lm_rec7_p90",
            f"{las_lm_tr_rec90} AS las_eff_lm_tr_rec7_p90",
            "saps.lm_p90::FLOAT AS aps_lm_p90",
            f"{la_rem_p90} AS la_eff_rem_p90",
            f"{la_rem_rec90} AS la_eff_rem_rec7_p90",
            f"{la_rem_rec97} AS la_eff_rem_rec7_p97",
            f"{la_lm_p90} AS la_eff_lm_p90",
            f"{la_lm_rec90} AS la_eff_lm_rec7_p90",
            f"(({la_lm_rec90}) - ({la_lm_p90}))::FLOAT AS la_eff_lm_drift_p90",
            f"{la_pf_rec90} AS la_eff_pre_flt_rec7_p90",
            f"{la_fd_rec90} AS la_eff_flt_delay_rec7_p90",
            f"{ls_rem_p90} AS ls_eff_rem_p90",
            f"{ls_rem_p97} AS ls_eff_rem_p97",
            f"{ls_rem_rec90} AS ls_eff_rem_rec7_p90",
            f"{ls_lm_p90} AS ls_eff_lm_p90",
            f"{ls_lm_rec90} AS ls_eff_lm_rec7_p90",
            f"(({ls_lm_rec90}) - ({ls_lm_p90}))::FLOAT AS ls_eff_lm_drift_p90",
            f"{ls_lm_tr_rec90} AS ls_eff_lm_tr_rec7_p90",
            f"{ls_wfc_rate} AS ls_eff_wfc_rate",
            f"{ls_wfc_wait} AS ls_eff_wfc_wait_p90",
            "sl.rem_p90::FLOAT AS lsp_rem_p90",
            "sl.rem_rec7_p90::FLOAT AS lsp_rem_rec7_p90",
            "sl.rem_rec7_p97::FLOAT AS lsp_rem_rec7_p97",
            "sl.lm_rec7_p90::FLOAT AS lsp_lm_rec7_p90",
        ])

        if use_port_to_lm:
            ch_ptl_p50 = _blend_sql("sc.ptl_p50", "sr.ptl_p50", "src.ptl_p50", "sl.ptl_p50", cnt_col="sc.cnt_ptl", m=m50)
            ch_ptl_p90 = _blend_sql("sc.ptl_p90", "sr.ptl_p90", "src.ptl_p90", "sl.ptl_p90", cnt_col="sc.cnt_ptl", m=m90)
            ch_ptl_rec90 = _blend_sql("sc.ptl_rec7_p90", "sr.ptl_rec7_p90", "src.ptl_rec7_p90", "sl.ptl_rec7_p90", cnt_col="sc.cnt_ptl_rec7", m=m90)
            la_ptl_rec90 = _blend_sql("sla.ptl_rec7_p90", "sr.ptl_rec7_p90", "sl.ptl_rec7_p90", cnt_col="sla.cnt_ptl_rec7", m=m90)
            las_ptl_p90 = _blend_sql("slas.ptl_p90", "saps.ptl_p90", "sls.ptl_p90", "sl.ptl_p90", cnt_col="slas.cnt_ptl", m=m90)
            las_ptl_rec90 = _blend_sql("slas.ptl_rec7_p90", "saps.ptl_rec7_p90", "sls.ptl_rec7_p90", "sl.ptl_rec7_p90", cnt_col="slas.cnt_ptl_rec7", m=m90)
            las_rem_rec90 = _blend_sql("slas.rem_rec7_p90", "saps.rem_rec7_p90", "sls.rem_rec7_p90", "sl.rem_rec7_p90", cnt_col="slas.cnt_rec7", m=m90)
            select_parts.extend([
                f"{ch_ptl_p50} AS ch_eff_ptl_p50",
                f"{ch_ptl_p90} AS ch_eff_ptl_p90",
                f"{ch_ptl_rec90} AS ch_eff_ptl_rec7_p90",
                f"(({ch_ptl_rec90}) - ({ch_ptl_p90}))::FLOAT AS ch_eff_ptl_drift_p90",
                f"{la_ptl_rec90} AS la_eff_ptl_rec7_p90",
                f"{las_ptl_p90} AS las_eff_ptl_p90",
                f"{las_ptl_rec90} AS las_eff_ptl_rec7_p90",
                f"{las_rem_rec90} AS las_eff_rem_rec7_p90",
            ])

        if use_city_stats:
            joins.append(
                f"LEFT JOIN {t_prefix}_lsp_st_city slsc ON slsc.asof_ts = b.asof_ts AND slsc.grp_key = b.lsp_state_city_key"
            )
            lsc_wfc_rate = _blend_sql("slsc.wfc_rate", "sls.wfc_rate", "sl.wfc_rate", cnt_col="slsc.cnt_wfc", m=m_rate)
            lsc_lm_p90 = _blend_sql("slsc.lm_p90", "sls.lm_p90", "sl.lm_p90", cnt_col="slsc.cnt_lm", m=m90)
            select_parts.extend([
                f"{lsc_wfc_rate} AS lsc_eff_wfc_rate",
                f"{lsc_lm_p90} AS lsc_eff_lm_p90",
            ])

    if feature_tier == "E3_LITE":
        joins.extend([
            "LEFT JOIN feat.load_ch lch ON lch.issue_date = b.issue_date AND lch.grp_key = COALESCE(NULLIF(b.shpp_chnl, '__MISSING__'), '__NA__')",
            "LEFT JOIN feat.load_la lla ON lla.issue_date = b.issue_date AND lla.grp_key = b.lsp_ap_key",
            "LEFT JOIN feat.load_ap lap ON lap.issue_date = b.issue_date AND lap.grp_key = COALESCE(NULLIF(b.end_airport_cd, '__MISSING__'), '__NO_AP__')",
        ])
        select_parts.extend([
            "COALESCE(lch.load_ratio_3_14, 1.0)::FLOAT AS ch_load_ratio_3_14",
            "COALESCE(lla.load_ratio_3_14, 1.0)::FLOAT AS la_load_ratio_3_14",
            "COALESCE(lla.load_ratio_3_30, 1.0)::FLOAT AS la_load_ratio_3_30",
            "COALESCE(lap.load_ratio_3_14, 1.0)::FLOAT AS ap_load_ratio_3_14",
        ])

    if feature_tier in ("E3", "E4"):
        joins.extend([
            "LEFT JOIN feat.load_ch lch ON lch.issue_date = b.issue_date AND lch.grp_key = COALESCE(NULLIF(b.shpp_chnl, '__MISSING__'), '__NA__')",
            "LEFT JOIN feat.load_la lla ON lla.issue_date = b.issue_date AND lla.grp_key = b.lsp_ap_key",
            "LEFT JOIN feat.load_ap lap ON lap.issue_date = b.issue_date AND lap.grp_key = COALESCE(NULLIF(b.end_airport_cd, '__MISSING__'), '__NO_AP__')",
            "LEFT JOIN feat.load_wh lwh ON lwh.issue_date = b.issue_date AND lwh.grp_key = COALESCE(NULLIF(b.stk_cate_tp_nm, '__MISSING__'), '__NA__')",
            "LEFT JOIN feat.load_lsp llsp ON llsp.issue_date = b.issue_date AND llsp.grp_key = COALESCE(NULLIF(b.lgs_company_nm, '__MISSING__'), '__NA__')",
            "LEFT JOIN feat.load_glob lgl ON lgl.issue_date = b.issue_date AND lgl.grp_key = '__ALL__'",
        ])
        select_parts.extend([
            "lch.load_ratio_3_14::FLOAT AS ch_load_ratio_3_14",
            "lch.load_ratio_3_30::FLOAT AS ch_load_ratio_3_30",
            "lla.load_ratio_3_14::FLOAT AS la_load_ratio_3_14",
            "lla.load_ratio_3_30::FLOAT AS la_load_ratio_3_30",
            "lap.load_ratio_3_14::FLOAT AS ap_load_ratio_3_14",
            "lap.load_ratio_3_30::FLOAT AS ap_load_ratio_3_30",
            "lwh.load_ratio_3_14::FLOAT AS wh_load_ratio_3_14",
            "llsp.load_ratio_3_14::FLOAT AS lsp_load_ratio_3_14",
            "lgl.load_ratio_3_14::FLOAT AS glob_load_ratio_3_14",
            "(CASE WHEN llsp.vol_3d >= 10.0 AND lch.vol_3d IS NOT NULL THEN LEAST(lch.vol_3d / llsp.vol_3d, 1.0) ELSE NULL END)::FLOAT AS ch_share_in_lsp_3d",
            "(CASE WHEN llsp.vol_3d >= 10.0 AND lla.vol_3d IS NOT NULL THEN LEAST(lla.vol_3d / llsp.vol_3d, 1.0) ELSE NULL END)::FLOAT AS la_share_in_lsp_3d",
            "lch.elap_p50_3d::FLOAT AS ch_elap_p50_3d",
            "lch.elap_p90_3d::FLOAT AS ch_elap_p90_3d",
            "lwh.elap_p90_3d::FLOAT AS wh_elap_p90_3d",
            "llsp.elap_p90_3d::FLOAT AS lsp_elap_p90_3d",
        ])

    sql = (
        base_cte
        + "\nSELECT\n  "
        + ",\n  ".join(select_parts)
        + "\nFROM base b\n"
        + "\n".join(joins)
    )

    con = duckdb.connect()
    try:
        con.execute(f"SET threads TO {int(threads)}")
        con.execute("SET memory_limit = '6GB'")
        con.execute(f"ATTACH '{RAW_DB.as_posix()}' AS raw (READ_ONLY)")
        con.execute(f"ATTACH '{Path(strict_cache or FEAT_DB).as_posix()}' AS feat (READ_ONLY)")
        df = con.execute(sql).df()
    finally:
        con.close()
    return df


class V2Encoder:
    """Fit-only categorical encoder with rare-city grouping (min_city_count=50)."""

    def __init__(
        self,
        feature_tier: str,
        min_city_count: int = 50,
        use_port_to_lm: bool = False,
        use_city_stats: bool = False,
    ):
        self.feature_tier = feature_tier
        self.min_city_count = min_city_count
        self.use_port_to_lm = bool(use_port_to_lm)
        self.use_city_stats = bool(use_city_stats)
        self.vocab: Dict[str, List[str]] = {}
        self.feature_cols: List[str] = list(CAT_COLS) + list(E1_NUM_COLS)
        if feature_tier in ("E2", "E3", "E3_LITE", "E4"):
            self.feature_cols.extend(E2_NUM_COLS)
            if self.use_port_to_lm:
                self.feature_cols.extend(PORT_TO_LM_NUM_COLS)
            if self.use_city_stats:
                self.feature_cols.extend(CITY_NUM_COLS)
        if feature_tier == "E3_LITE":
            self.feature_cols.extend(E3_LITE_NUM_COLS)
        elif feature_tier in ("E3", "E4"):
            self.feature_cols.extend(E3_NUM_COLS)

    def fit(self, df: pd.DataFrame) -> "V2Encoder":
        for c in CAT_COLS:
            s = df[c].astype(str)
            if c == "shpp_city_nm":
                vc = s.value_counts()
                keep = sorted(vc[vc >= self.min_city_count].index.tolist())
                self.vocab[c] = keep
            else:
                self.vocab[c] = sorted(s.unique().tolist())
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        out: Dict[str, object] = {}
        for c in CAT_COLS:
            # Native pandas.Categorical maps unseen categories to NaN cleanly,
            # eliminating LightGBM's negative-code warning while keeping identical splits.
            out[c] = pd.Categorical(df[c].astype(str), categories=self.vocab[c])
        for c in self.feature_cols:
            if c in CAT_COLS:
                continue
            out[c] = df[c].to_numpy(dtype=np.float32, copy=False)
        res = pd.DataFrame(out)
        gc.collect()
        return res
