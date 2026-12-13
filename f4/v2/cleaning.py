"""V2.1 data cleaning SQL expressions, 43-node physical stage definitions, and fold specs.

Strictly implements all locked rules from docs/08_业务理解与讨论记录.md (Sections 6-13, Anomalies 1-4)
and docs/09_下一阶段动态模型实验协议.md without touching any protected historical files.

V2.1 fixes & additions (verified against cache/data.duckdb):
1. BT_0001 (3P): dispatch anchor fixed to accept_time (NOT outsend_time), so wh_h = accept - issue
   (~49h) and lm_h = sign - accept (~90.5h) accurately separate 3P merchant prep vs US last-mile.
2. Air flight duration flt_h fixed to arrive_time - takeoff_time (2.783M rows), NOT
   arrived_unload_place_time (which precedes takeoff 99.97% of the time).
3. Unified last-mile lm_h fixed to sign_time - accept_time (100% non-null across all 5.267M rows,
   0 inversions), covering OT_0001/0003/0004 (including 100% of LSP_0005) as well as OT_0002.
4. Adds 3 high-signal physical stages:
   - flt_delay_h = takeoff_time - plantakeoff_time (2.307M rows, P90=+20.1h, early congestion signal)
   - sub_wh_h = mainreceive_time - subfillcar_time (142.8K rows, MC_0002/0004 consolidation, P50=99h)
   - lm_tr_h = outsend_time - accept_time (5.267M rows, US linehaul completing BEFORE sign_time)
   - cust_w_h extended to COALESCE(outbound_transfer_time, customs_clear_time) - arrive_time
5. Adds newly mined high-interaction keys:
   - air_pair_key = start_airport_cd | end_airport_cd (90-117h air corridor spread)
   - ap_state_key = end_airport_cd | shpp_prvn_nm (85h US landing-to-state distance proxy)
   - lsp_ap_state_key = lgs_company_nm | end_airport_cd | shpp_prvn_nm
"""

from __future__ import annotations

from typing import Dict


# Locked fold definitions for both validation tracks:
# - Track S: strict causal online regime (sign_time < C), matching config/experiment.json
# - Track F: full-label competition mirror (pay_time < C -> pay_time in [C, E))
TRACK_S_FOLDS: Dict[str, Dict[str, str]] = {
    "F1": {"C": "2026-09-01 00:00:00", "E": "2026-09-06 00:00:00"},
    "F2": {"C": "2026-09-06 00:00:00", "E": "2026-09-11 00:00:00"},
    "F3": {"C": "2026-09-11 00:00:00", "E": "2026-09-21 00:00:00"},
}

TRACK_F_FOLDS: Dict[str, Dict[str, str]] = {
    "P1": {"C": "2026-09-01 00:00:00", "E": "2026-09-06 00:00:00"},
    "P2": {"C": "2026-09-06 00:00:00", "E": "2026-09-11 00:00:00"},
    "P3": {"C": "2026-09-11 00:00:00", "E": "2026-09-21 00:00:00"},
}

# Snapshot dates (3-day cadence + exact fold cutoffs) for strictly causal feature tables
SNAPSHOT_DATES = [
    "2026-08-03 00:00:00",
    "2026-08-06 00:00:00",
    "2026-08-09 00:00:00",
    "2026-08-12 00:00:00",
    "2026-08-15 00:00:00",
    "2026-08-18 00:00:00",
    "2026-08-21 00:00:00",
    "2026-08-24 00:00:00",
    "2026-08-27 00:00:00",
    "2026-08-30 00:00:00",
    "2026-09-01 00:00:00",
    "2026-09-04 00:00:00",
    "2026-09-06 00:00:00",
    "2026-09-09 00:00:00",
    "2026-09-11 00:00:00",
    "2026-09-14 00:00:00",
    "2026-09-17 00:00:00",
    "2026-09-21 00:00:00",
]


# Reusable SQL fragments (Anomaly 1-4 & newly mined physical interaction keys)
ROUTE_KEY_SQL = (
    "COALESCE(stk_cate_tp_nm, '__NA__') || '|' || "
    "COALESCE(mode_category, '__NA__') || '|' || "
    "COALESCE(operation_type, '__NA__') || '|' || "
    "COALESCE(end_airport_cd, '__NO_AP__')"
)

ROUTE_COARSE_SQL = (
    "COALESCE(stk_cate_tp_nm, '__NA__') || '|' || "
    "COALESCE(mode_category, '__NA__') || '|' || "
    "COALESCE(operation_type, '__NA__')"
)

AIR_PAIR_KEY_SQL = (
    "COALESCE(start_airport_cd, '__NO_AP__') || '|' || "
    "COALESCE(end_airport_cd, '__NO_AP__')"
)

AP_STATE_KEY_SQL = (
    "COALESCE(end_airport_cd, '__NO_AP__') || '|' || "
    "COALESCE(shpp_prvn_nm, '__NA__')"
)

LSP_AP_STATE_KEY_SQL = (
    "COALESCE(lgs_company_nm, '__NA__') || '|' || "
    "COALESCE(end_airport_cd, '__NO_AP__') || '|' || "
    "COALESCE(shpp_prvn_nm, '__NA__')"
)

LSP_AP_KEY_SQL = (
    "COALESCE(lgs_company_nm, '__NA__') || '|' || "
    "COALESCE(end_airport_cd, '__NO_AP__')"
)

LSP_STATE_KEY_SQL = (
    "COALESCE(lgs_company_nm, '__NA__') || '|' || "
    "COALESCE(shpp_prvn_nm, '__NA__')"
)

LSP_STATE_CITY_KEY_SQL = (
    "COALESCE(lgs_company_nm, '__NA__') || '|' || "
    "COALESCE(shpp_prvn_nm, '__NA__') || '|' || "
    "COALESCE(shpp_city_nm, '__NA__')"
)

# Anomaly 2 locked weight cleaning rule:
# outlier if weight <= 0 OR weight > 100kg (100000g) OR unit_weight > 70kg (70000g)
WEIGHT_OUTLIER_COND_SQL = (
    "(weight IS NULL OR weight <= 0 OR weight > 100000.0 "
    "OR (weight / GREATEST(COALESCE(pkg_goods_cnt, 1), 1)) > 70000.0)"
)

WEIGHT_IS_OUTLIER_SQL = f"CASE WHEN {WEIGHT_OUTLIER_COND_SQL} THEN 1 ELSE 0 END"
WEIGHT_CLEAN_SQL = f"CASE WHEN {WEIGHT_OUTLIER_COND_SQL} THEN NULL ELSE weight END"
UNIT_WEIGHT_CLEAN_SQL = (
    f"CASE WHEN {WEIGHT_OUTLIER_COND_SQL} THEN NULL "
    "ELSE weight / GREATEST(COALESCE(pkg_goods_cnt, 1), 1) END"
)


# Standard 43-node physical stage durations & completion timestamps (docs/08 Sections 6-8 + V2.1)
STAGE_BASE_CTE_SQL = f"""
SELECT
    pkg_no,
    lgs_company_nm,
    shpp_chnl,
    mode_category,
    business_tp,
    operation_type,
    stk_cate_tp_nm,
    start_airport_cd,
    end_airport_cd,
    shpp_prvn_nm,
    shpp_city_nm,
    {ROUTE_KEY_SQL} AS route_key,
    {ROUTE_COARSE_SQL} AS route_coarse,
    {AIR_PAIR_KEY_SQL} AS air_pair_key,
    {AP_STATE_KEY_SQL} AS ap_state_key,
    {LSP_AP_STATE_KEY_SQL} AS lsp_ap_state_key,
    {LSP_AP_KEY_SQL} AS lsp_ap_key,
    {LSP_STATE_KEY_SQL} AS lsp_state_key,
    {LSP_STATE_CITY_KEY_SQL} AS lsp_state_city_key,
    pay_time,
    issue_time,
    sign_time,
    CAST(pay_time AS DATE) AS pay_date,
    CAST(issue_time AS DATE) AS issue_date,
    elapsed_hours,
    y_total_hours,
    remaining_hours,
    -- Stage 1: Warehouse / 3P Merchant Dispatch
    -- BT_0001 (3P): accept_time; BT_0002 (Platform): combine_pkg_send_time (fixes MC_0002 trap)
    CASE WHEN business_tp = 'BT_0001' THEN accept_time ELSE combine_pkg_send_time END AS wh_out_ts,
    CASE
        WHEN (CASE WHEN business_tp = 'BT_0001' THEN accept_time ELSE combine_pkg_send_time END) IS NOT NULL
         AND issue_time IS NOT NULL
         AND (CASE WHEN business_tp = 'BT_0001' THEN accept_time ELSE combine_pkg_send_time END) >= issue_time
         AND (epoch(CASE WHEN business_tp = 'BT_0001' THEN accept_time ELSE combine_pkg_send_time END) - epoch(issue_time)) / 3600.0 <= 720.0
        THEN (epoch(CASE WHEN business_tp = 'BT_0001' THEN accept_time ELSE combine_pkg_send_time END) - epoch(issue_time)) / 3600.0
        ELSE NULL
    END AS wh_h,
    -- Branch A: Sub-warehouse consolidation transfer (MC_0002 / MC_0004)
    mainreceive_time AS sub_wh_ts,
    CASE
        WHEN mainreceive_time IS NOT NULL
         AND subfillcar_time IS NOT NULL
         AND mainreceive_time >= subfillcar_time
         AND (epoch(mainreceive_time) - epoch(subfillcar_time)) / 3600.0 <= 720.0
        THEN (epoch(mainreceive_time) - epoch(subfillcar_time)) / 3600.0
        ELSE NULL
    END AS sub_wh_h,
    -- Branch B-1: Pre-flight queue wait (BT_0002 air)
    takeoff_time AS pre_flt_ts,
    CASE
        WHEN business_tp = 'BT_0002'
         AND takeoff_time IS NOT NULL
         AND combine_pkg_send_time IS NOT NULL
         AND takeoff_time >= combine_pkg_send_time
         AND (epoch(takeoff_time) - epoch(combine_pkg_send_time)) / 3600.0 <= 720.0
        THEN (epoch(takeoff_time) - epoch(combine_pkg_send_time)) / 3600.0
        ELSE NULL
    END AS pre_flt_h,
    -- Branch B-2: Flight takeoff delay vs schedule (takeoff - plantakeoff, signed, clipped [-24, 336])
    CASE
        WHEN takeoff_time IS NOT NULL AND plantakeoff_time IS NOT NULL
        THEN LEAST(GREATEST(-24.0, (epoch(takeoff_time) - epoch(plantakeoff_time)) / 3600.0), 336.0)
        ELSE NULL
    END AS flt_delay_h,
    -- Branch B-3: Air flight duration (arrive_time - takeoff_time)
    arrive_time AS flt_ts,
    CASE
        WHEN arrive_time IS NOT NULL
         AND takeoff_time IS NOT NULL
         AND arrive_time >= takeoff_time
         AND (epoch(arrive_time) - epoch(takeoff_time)) / 3600.0 <= 240.0
        THEN (epoch(arrive_time) - epoch(takeoff_time)) / 3600.0
        ELSE NULL
    END AS flt_h,
    -- Branch B-4: Parallel customs / port release waiting after landing (covers OT_0002/0003/0004)
    COALESCE(outbound_transfer_time, customs_clear_time) AS cust_ts,
    CASE
        WHEN COALESCE(outbound_transfer_time, customs_clear_time) IS NOT NULL
         AND arrive_time IS NOT NULL
        THEN LEAST(GREATEST(0.0, (epoch(COALESCE(outbound_transfer_time, customs_clear_time)) - epoch(arrive_time)) / 3600.0), 720.0)
        ELSE NULL
    END AS cust_w_h,
    -- Branch B-5: Port release to carrier acceptance (critical for LSP_0003 OT_0003 ~84.5h & OT_0002)
    accept_time AS port_to_lm_ts,
    CASE
        WHEN accept_time IS NOT NULL
         AND COALESCE(outbound_transfer_time, customs_clear_time) IS NOT NULL
         AND accept_time >= COALESCE(outbound_transfer_time, customs_clear_time)
         AND (epoch(accept_time) - epoch(COALESCE(outbound_transfer_time, customs_clear_time))) / 3600.0 <= 720.0
        THEN (epoch(accept_time) - epoch(COALESCE(outbound_transfer_time, customs_clear_time))) / 3600.0
        ELSE NULL
    END AS port_to_lm_h,
    -- Stage 3a: US linehaul transit (outsend - accept, 100% non-null, observable BEFORE sign_time!)
    outsend_time AS lm_tr_ts,
    CASE
        WHEN outsend_time IS NOT NULL
         AND accept_time IS NOT NULL
         AND outsend_time >= accept_time
         AND (epoch(outsend_time) - epoch(accept_time)) / 3600.0 <= 1000.0
        THEN (epoch(outsend_time) - epoch(accept_time)) / 3600.0
        ELSE NULL
    END AS lm_tr_h,
    -- Stage 3: Unified Last-Mile Delivery (sign - accept, 100% non-null across all 5.267M rows)
    CASE
        WHEN sign_time IS NOT NULL
         AND accept_time IS NOT NULL
         AND sign_time >= accept_time
         AND (epoch(sign_time) - epoch(accept_time)) / 3600.0 <= 1440.0
        THEN (epoch(sign_time) - epoch(accept_time)) / 3600.0
        ELSE NULL
    END AS lm_h,
    -- Anomaly 3: Self-pickup indicator and Winsorized wait duration (capped at 336h = 14d)
    CASE WHEN wait_for_collect_time IS NOT NULL THEN 1.0 ELSE 0.0 END AS wfc_flag,
    CASE
        WHEN wait_for_collect_time IS NOT NULL AND sign_time IS NOT NULL AND sign_time >= wait_for_collect_time
        THEN LEAST((epoch(sign_time) - epoch(wait_for_collect_time)) / 3600.0, 336.0)
        ELSE NULL
    END AS wfc_wait_h
FROM train
"""
