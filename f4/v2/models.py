"""V2/V3 LightGBM (+ optional CatBoost) multi-quantile models predicting remaining_hours.

V3 first-principles upgrades:
1. Multi-point conditional CDF knots: V3_QUANTILE_ALPHAS = (0.50, 0.75, 0.85, 0.90, 0.95, 0.975)
   enabling exact parcel-level 2-multiplier Lagrangian optimization in calibration.py.
2. Mild inverse-share provider balance weights: w_i ~ share_g^(-gamma) (gamma=0.30, capped 3x)
   so small providers (5.2% rows, 50% official penalty weight) receive proper tree split capacity.
3. Physical decoupling (DecoupledQuantileModel): separate specialized models for BT_0001 (3P)
   and BT_0002 (Platform), eliminating cross-regime split interference and physically isolating
   LSP_0001's new BT_0002 air channels (CH_0053/0051) from its 36K old BT_0001 3P history.
4. Quantile-equivariant log1p transform & linear+log1p ensemble (Q_tau(log1p(Y)|x) = log1p(Q_tau(Y|x))),
   naturally capturing multiplicative congestion and 4x cross-provider scale heterogeneity.
"""

from __future__ import annotations

import gc
from typing import Dict, List, Optional, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd

from .features import CAT_COLS, V2Encoder


V3_QUANTILE_ALPHAS: Tuple[float, ...] = (0.50, 0.75, 0.85, 0.90, 0.95, 0.975)
V4_QUANTILE_ALPHAS: Tuple[float, ...] = (0.50, 0.75, 0.85, 0.90, 0.925, 0.95, 0.975, 0.985)

DEFAULT_LGB_PARAMS: Dict = {
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_child_samples": 150,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "reg_alpha": 1.0,
    "reg_lambda": 5.0,
    "max_bin": 255,
    "num_threads": 16,
    "seed": 2026,
    "deterministic": True,
    "force_col_wise": True,
    "verbosity": -1,
}


def compute_time_decay_weights(
    timestamps: pd.Series,
    ref_time: str,
    half_life_days: Optional[float] = None,
) -> Optional[np.ndarray]:
    """Exponential decay weights w_i = 0.5 ** (age_days / half_life_days)."""
    if half_life_days is None or half_life_days <= 0:
        return None
    ref = pd.Timestamp(ref_time)
    age_days = np.maximum(0.0, (ref - pd.to_datetime(timestamps)).dt.total_seconds().to_numpy(dtype=np.float64) / 86400.0)
    w = np.power(0.5, age_days / float(half_life_days))
    w = w / np.mean(w)
    return w.astype(np.float32)


def compute_provider_balance_weights(
    providers: np.ndarray,
    gamma: float = 0.30,
    max_boost: float = 3.0,
) -> Optional[np.ndarray]:
    """Mild inverse-share weights w_i ~ share_g^(-gamma) so small providers get tree capacity."""
    if gamma is None or gamma <= 0:
        return None
    g = np.asarray(providers, str)
    uniq, cnts = np.unique(g, return_counts=True)
    n = float(len(g))
    raw_map = {str(k): (float(c) / n) ** (-float(gamma)) for k, c in zip(uniq, cnts)}
    # Cap boost relative to largest provider weight
    min_raw = min(raw_map.values())
    capped = {k: min(v, min_raw * float(max_boost)) for k, v in raw_map.items()}
    w = np.array([capped[str(x)] for x in g], dtype=np.float64)
    w = w / np.mean(w)
    return w.astype(np.float32)


def combine_sample_weights(*weights: Optional[np.ndarray]) -> Optional[np.ndarray]:
    """Multiply any non-None weight vectors and normalize mean to 1.0."""
    active = [np.asarray(w, dtype=np.float64) for w in weights if w is not None]
    if not active:
        return None
    out = active[0].copy()
    for w in active[1:]:
        out *= w
    out /= max(float(np.mean(out)), 1e-12)
    return out.astype(np.float32)


def _train_single_lgb_bundle(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    cat_cols: List[str],
    alphas: Tuple[float, ...],
    X_val: Optional[pd.DataFrame],
    y_val: Optional[np.ndarray],
    w_train: Optional[np.ndarray],
    w_val: Optional[np.ndarray],
    params_override: Optional[Dict],
    max_rounds: int,
    early_stopping_rounds: int,
    fixed_rounds: Optional[Dict[float, int]],
    use_log1p: bool = False,
) -> Tuple[Dict[float, lgb.Booster], Dict[float, int]]:
    base_params = dict(DEFAULT_LGB_PARAMS)
    if params_override:
        base_params.update(params_override)

    y_tr_t = np.log1p(np.maximum(0.0, y_train)).astype(np.float32) if use_log1p else y_train
    y_va_t = (
        np.log1p(np.maximum(0.0, y_val)).astype(np.float32)
        if (use_log1p and y_val is not None)
        else y_val
    )

    boosters: Dict[float, lgb.Booster] = {}
    best_iters: Dict[float, int] = {}

    for alpha in alphas:
        params = dict(base_params)
        params["objective"] = "quantile"
        params["metric"] = "quantile"
        params["alpha"] = float(alpha)

        dtrain = lgb.Dataset(
            X_train,
            label=y_tr_t,
            weight=w_train,
            categorical_feature=cat_cols,
            free_raw_data=True,
        )
        kwargs = {}
        rounds = fixed_rounds[alpha] if (fixed_rounds and alpha in fixed_rounds) else max_rounds
        if X_val is not None and y_va_t is not None and not (fixed_rounds and alpha in fixed_rounds):
            dval = lgb.Dataset(
                X_val,
                label=y_va_t,
                weight=w_val,
                reference=dtrain,
                categorical_feature=cat_cols,
                free_raw_data=True,
            )
            kwargs["valid_sets"] = [dval]
            kwargs["callbacks"] = [lgb.early_stopping(early_stopping_rounds, verbose=False)]

        booster = lgb.train(params, dtrain, num_boost_round=rounds, **kwargs)
        best_it = int(booster.best_iteration) if getattr(booster, "best_iteration", 0) else int(rounds)
        boosters[alpha] = booster
        best_iters[alpha] = best_it
        del dtrain
        gc.collect()

    return boosters, best_iters


def fit_quantile_bundle(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    cat_cols: List[str],
    alphas: Tuple[float, ...] = (0.50, 0.90, 0.97),
    X_val: Optional[pd.DataFrame] = None,
    y_val: Optional[np.ndarray] = None,
    w_train: Optional[np.ndarray] = None,
    w_val: Optional[np.ndarray] = None,
    params_override: Optional[Dict] = None,
    max_rounds: int = 800,
    early_stopping_rounds: int = 50,
    fixed_rounds: Optional[Dict[float, int]] = None,
    target_transform: str = "linear",
    log_params_override: Optional[Dict] = None,
) -> Tuple[Dict, Dict[float, int]]:
    """Train Pinball LightGBM bundle in 'linear', 'log1p', or 'blend' (linear+log1p) space."""
    if target_transform == "linear":
        return _train_single_lgb_bundle(
            X_train, y_train, cat_cols, alphas, X_val, y_val, w_train, w_val,
            params_override, max_rounds, early_stopping_rounds, fixed_rounds, use_log1p=False,
        )
    if target_transform == "log1p":
        log_ov = dict(params_override or {})
        if log_params_override:
            log_ov.update(log_params_override)
        b_log, it_log = _train_single_lgb_bundle(
            X_train, y_train, cat_cols, alphas, X_val, y_val, w_train, w_val,
            log_ov or None, max_rounds, early_stopping_rounds, fixed_rounds, use_log1p=True,
        )
        return {"__mode__": "log1p", "log": b_log}, it_log
    if target_transform == "blend":
        fr_lin = fixed_rounds.get("lin") if (isinstance(fixed_rounds, dict) and "lin" in fixed_rounds) else fixed_rounds
        fr_log = fixed_rounds.get("log") if (isinstance(fixed_rounds, dict) and "log" in fixed_rounds) else fixed_rounds
        log_ov = dict(params_override or {})
        if log_params_override:
            log_ov.update(log_params_override)
        b_lin, it_lin = _train_single_lgb_bundle(
            X_train, y_train, cat_cols, alphas, X_val, y_val, w_train, w_val,
            params_override, max_rounds, early_stopping_rounds, fr_lin, use_log1p=False,
        )
        b_log, it_log = _train_single_lgb_bundle(
            X_train, y_train, cat_cols, alphas, X_val, y_val, w_train, w_val,
            log_ov or None, max_rounds, early_stopping_rounds, fr_log, use_log1p=True,
        )
        it_avg = {a: int(round(0.5 * (it_lin[a] + it_log[a]))) for a in alphas}
        return {"__mode__": "blend", "lin": b_lin, "log": b_log, "__iters__": {"lin": it_lin, "log": it_log}}, it_avg
    raise ValueError(f"Unknown target_transform={target_transform}")


def _predict_raw_quantiles(bundle: Dict, X: pd.DataFrame) -> Dict[float, np.ndarray]:
    mode = bundle.get("__mode__", "linear")
    if mode == "log1p":
        out = {}
        for alpha, booster in bundle["log"].items():
            p = booster.predict(X, num_iteration=booster.best_iteration if booster.best_iteration > 0 else None)
            out[alpha] = np.maximum(0.0, np.expm1(np.clip(np.asarray(p, dtype=np.float64), -5.0, 10.0)))
        return out
    if mode == "blend":
        out = {}
        for alpha in bundle["lin"]:
            p_lin = bundle["lin"][alpha].predict(X, num_iteration=bundle["lin"][alpha].best_iteration or None)
            p_log = bundle["log"][alpha].predict(X, num_iteration=bundle["log"][alpha].best_iteration or None)
            q_lin = np.maximum(0.0, np.asarray(p_lin, dtype=np.float64))
            q_log = np.maximum(0.0, np.expm1(np.clip(np.asarray(p_log, dtype=np.float64), -5.0, 10.0)))
            out[alpha] = 0.5 * q_lin + 0.5 * q_log
        return out
    out = {}
    for alpha, booster in bundle.items():
        p = booster.predict(X, num_iteration=booster.best_iteration if booster.best_iteration > 0 else None)
        out[alpha] = np.maximum(0.0, np.asarray(p, dtype=np.float64))
    return out


def predict_quantile_bundle(
    boosters: Dict,
    X: pd.DataFrame,
    elapsed: np.ndarray,
    epsilon: float = 1e-6,
) -> Dict[str, np.ndarray]:
    """Predict monotonic quantile remaining hours, CDF matrix, and base total-hours promise."""
    preds = _predict_raw_quantiles(boosters, X)

    sorted_alphas = sorted(preds.keys())
    for i in range(1, len(sorted_alphas)):
        a_prev, a_cur = sorted_alphas[i - 1], sorted_alphas[i]
        preds[a_cur] = np.maximum(preds[a_prev], preds[a_cur])

    e = np.asarray(elapsed, dtype=np.float64)
    # Support both (0.50, 0.90, 0.97) and V3 6-knot (0.50, 0.75, 0.85, 0.90, 0.95, 0.975)
    q90 = preds[0.90]
    if 0.97 in preds:
        q97 = preds[0.97]
    elif 0.975 in preds and 0.95 in preds:
        # Linear interpolation between 0.95 and 0.975 => 0.97 is 80% of the way
        q97 = 0.2 * preds[0.95] + 0.8 * preds[0.975]
    else:
        q97 = preds[sorted_alphas[-1]]

    base_rem = np.maximum(q90, q97 - 24.0)
    base_total = np.maximum(e + base_rem, e + epsilon)

    # Stack full CDF knots in total-hours space: shape (n, K)
    cdf_alphas = np.array(sorted_alphas, dtype=np.float64)
    cdf_rem = np.column_stack([preds[a] for a in sorted_alphas])
    cdf_total = e[:, None] + cdf_rem

    out: Dict[str, np.ndarray] = {
        "q90_rem": q90,
        "q97_rem": q97,
        "base_rem": base_rem,
        "base_total": base_total,
        "cdf_alphas": cdf_alphas,
        "cdf_total": cdf_total,
    }
    if 0.50 in preds:
        out["q50_rem"] = preds[0.50]
        out["spread_rem"] = np.maximum(0.0, q97 - preds[0.50])
    return out


class DecoupledQuantileModel:
    """Physically decoupled quantile model: separate sub-models for BT_0001 (3P) and BT_0002 (Platform).

    Benefits:
    - Each world uses its own physical splits (air/customs/sub-warehouse vs 3P elapsed/LM).
    - LSP_0001's new BT_0002 air channels (CH_0053/0051) are 100% scored by the BT_0002 model,
      never contaminated by LSP_0001's 36K old BT_0001 3P training rows.
    """

    def __init__(
        self,
        feature_tier: str,
        alphas: Tuple[float, ...] = V3_QUANTILE_ALPHAS,
        target_transform: str = "blend",
        provider_gamma: float = 0.30,
        max_rounds: int = 450,
        early_stopping_rounds: int = 40,
        es_days: int = 4,
        es_mode: str = "tail_days",
        use_port_to_lm: bool = False,
        use_city_stats: bool = False,
        log_params_override: Optional[Dict] = None,
    ):
        self.feature_tier = feature_tier
        self.alphas = alphas
        self.target_transform = target_transform
        self.provider_gamma = provider_gamma
        self.max_rounds = max_rounds
        self.early_stopping_rounds = early_stopping_rounds
        self.es_days = es_days
        self.es_mode = es_mode
        self.use_port_to_lm = bool(use_port_to_lm)
        self.use_city_stats = bool(use_city_stats)
        self.log_params_override = log_params_override
        self.encoders: Dict[str, V2Encoder] = {}
        self.bundles: Dict[str, Dict] = {}
        self.best_iters: Dict[str, Dict[float, int]] = {}
        self.best_iters_by_xf: Dict[str, Dict[str, Dict[float, int]]] = {}

    def fit(
        self,
        df_tr: pd.DataFrame,
        time_col: str,
        ref_time: str,
        half_life_days: Optional[float] = None,
        extra_weights: Optional[np.ndarray] = None,
        fixed_rounds_by_bt: Optional[Dict[str, Dict[float, int]]] = None,
        drop_sparse_cols: Optional[List[str]] = None,
    ) -> "DecoupledQuantileModel":
        for bt in ("BT_0001", "BT_0002"):
            mask = (df_tr["business_tp"] == bt).to_numpy()
            if int(mask.sum()) < 500:
                continue
            sub = df_tr.loc[mask]
            ew_sub = extra_weights[mask] if extra_weights is not None else None

            enc = V2Encoder(
                feature_tier=self.feature_tier,
                use_port_to_lm=self.use_port_to_lm,
                use_city_stats=self.use_city_stats,
            ).fit(sub)
            self.encoders[bt] = enc

            w_prov = compute_provider_balance_weights(sub["lgs_company_nm"].to_numpy(dtype=str), gamma=self.provider_gamma)
            w_td = compute_time_decay_weights(sub[time_col], ref_time=ref_time, half_life_days=half_life_days)
            w_all = combine_sample_weights(w_prov, w_td, ew_sub)

            f_rounds = fixed_rounds_by_bt.get(bt) if fixed_rounds_by_bt else None
            if f_rounds is None:
                ts_col = pd.to_datetime(sub[time_col])
                max_t = ts_col.max()
                if self.es_mode == "stratified_recent":
                    # Sample 15% deterministically from the recent 10 days (prevents a single-day
                    # shock like 09-03 typhoon or extreme 4-day censoring from halting early stopping)
                    recent_cut = max_t - pd.Timedelta(days=10)
                    in_recent = (ts_col >= recent_cut).to_numpy()
                    rng = np.random.default_rng(2026)
                    is_es = np.zeros(len(sub), dtype=bool)
                    rec_idx = np.where(in_recent)[0]
                    if len(rec_idx) >= 2000:
                        pick = rng.choice(rec_idx, size=max(2000, int(0.18 * len(rec_idx))), replace=False)
                        is_es[pick] = True
                else:
                    es_cut = max_t - pd.Timedelta(days=self.es_days)
                    is_es = (ts_col >= es_cut).to_numpy()
                if int(is_es.sum()) < 2000 or int((~is_es).sum()) < 5000:
                    is_es = np.zeros(len(sub), dtype=bool)
                    is_es[int(len(sub) * 0.85):] = True
                X_tr = enc.transform(sub.loc[~is_es])
                X_es = enc.transform(sub.loc[is_es])
                if drop_sparse_cols:
                    for c in drop_sparse_cols:
                        if c in X_tr.columns:
                            X_tr[c] = np.nan
                            X_es[c] = np.nan
                y_tr = sub.loc[~is_es, "remaining_hours"].to_numpy(dtype=np.float32)
                y_es = sub.loc[is_es, "remaining_hours"].to_numpy(dtype=np.float32)
                w_tr = w_all[~is_es] if w_all is not None else None
                w_es = w_all[is_es] if w_all is not None else None
                bundle, iters = fit_quantile_bundle(
                    X_tr, y_tr, cat_cols=CAT_COLS, alphas=self.alphas,
                    X_val=X_es, y_val=y_es, w_train=w_tr, w_val=w_es,
                    max_rounds=self.max_rounds, early_stopping_rounds=self.early_stopping_rounds,
                    target_transform=self.target_transform,
                    log_params_override=self.log_params_override,
                )
                del X_tr, X_es
            else:
                X_tr = enc.transform(sub)
                if drop_sparse_cols:
                    for c in drop_sparse_cols:
                        if c in X_tr.columns:
                            X_tr[c] = np.nan
                y_tr = sub["remaining_hours"].to_numpy(dtype=np.float32)
                bundle, iters = fit_quantile_bundle(
                    X_tr, y_tr, cat_cols=CAT_COLS, alphas=self.alphas,
                    w_train=w_all, fixed_rounds=f_rounds,
                    target_transform=self.target_transform,
                    log_params_override=self.log_params_override,
                )
                del X_tr

            self.bundles[bt] = bundle
            self.best_iters[bt] = iters
            if isinstance(bundle, dict) and "__iters__" in bundle:
                self.best_iters_by_xf[bt] = bundle["__iters__"]
            gc.collect()
        return self

    def predict(
        self,
        df_pred: pd.DataFrame,
        drop_sparse_cols: Optional[List[str]] = None,
        epsilon: float = 1e-6,
    ) -> Dict[str, np.ndarray]:
        n = len(df_pred)
        n_knots = len(self.alphas)
        q90 = np.empty(n, dtype=np.float64)
        q97 = np.empty(n, dtype=np.float64)
        q50 = np.empty(n, dtype=np.float64)
        base_rem = np.empty(n, dtype=np.float64)
        base_total = np.empty(n, dtype=np.float64)
        spread_rem = np.empty(n, dtype=np.float64)
        cdf_total = np.empty((n, n_knots), dtype=np.float64)
        cdf_alphas = np.array(sorted(self.alphas), dtype=np.float64)

        for bt, bundle in self.bundles.items():
            mask = (df_pred["business_tp"] == bt).to_numpy()
            if not np.any(mask):
                continue
            sub = df_pred.loc[mask]
            X = self.encoders[bt].transform(sub)
            if drop_sparse_cols:
                for c in drop_sparse_cols:
                    if c in X.columns:
                        X[c] = np.nan
            p = predict_quantile_bundle(bundle, X, sub["elapsed_hours"].to_numpy(dtype=np.float64), epsilon=epsilon)
            q90[mask] = p["q90_rem"]
            q97[mask] = p["q97_rem"]
            q50[mask] = p["q50_rem"]
            base_rem[mask] = p["base_rem"]
            base_total[mask] = p["base_total"]
            spread_rem[mask] = p["spread_rem"]
            cdf_total[mask] = p["cdf_total"]
            del X
        gc.collect()
        return {
            "q50_rem": q50,
            "q90_rem": q90,
            "q97_rem": q97,
            "base_rem": base_rem,
            "base_total": base_total,
            "spread_rem": spread_rem,
            "cdf_alphas": cdf_alphas,
            "cdf_total": cdf_total,
        }
