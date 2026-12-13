"""V2.1 Asymmetric-Risk, Censored (Kaplan-Meier), Weighted, and Spread-Aware Calibration.

Official scoring formula:
  A = |mean(T_i) - mean(y_i)|
      + 500 * sum_g max(0, 0.90 - r_g)
      + 500 * sum_g max(0, s_g - 0.03)

V2.1 upgrades:
1. CensoredBufferedObjective (Track S strict causal online regime):
   Uses right-censored pairs (obs_t, event) at cutoff C where event = I(sign_time < C)
   and obs_t = y_total_hours if event==1 else (C - pay_time)_hours.
   Evaluates unbiased r_g(d) = 1 - S_KM(d) and s_g(d) = S_KM(d + 24) via exact vectorized
   Kaplan-Meier survival curves (100% strictly causal, ZERO sign_time >= C leakage),
   eliminating the -147.8h LSP_0004 right-censoring calibration collapse!
2. WeightedBufferedObjective (Track F full-label mirror & final submission):
   Supports exponential time-decay sample weights over wider (e.g. 14d OOF) calibration windows,
   balancing recency with tail sample size for small providers.
3. SpreadAwareAsymmetricCalibrator (Lagrangian intra-provider tail allocation):
   Adjusts per-parcel promise via b_i + alpha_g * (spread_i - med_spread_g) + d_g on
   large providers (share >= 0.05), compressing expensive flat heavy tails while tightening
   high-density sharp parcels to cut ME without triggering penalties.
4. Volatility-informed asymmetric safety margins calibrated to empirical 5d P97 drift & test share.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import numpy as np

from f4.calibration import ExactObjective, official_metrics
from f4.models import empirical_quantile


# Empirical 5-day P97 drift volatility (hours) measured on 08-12..09-20 via DuckDB
PROVIDER_DRIFT_VOL: Dict[str, float] = {
    "LSP_0001": 21.6,
    "LSP_0002": 19.4,
    "LSP_0003": 20.2,
    "LSP_0004": 36.1,
    "LSP_0005": 13.8,
    "LSP_0006": 15.2,
    "LSP_0007": 25.4,
    "LSP_0008": 22.7,
}


def _km_curve(t: np.ndarray, event: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute right-continuous Kaplan-Meier survival curve (u_t, surv) in O(n log n)."""
    order = np.argsort(t, kind="mergesort")
    t_s = t[order]
    e_s = event[order].astype(np.float64)
    n = len(t_s)
    uniq_t, idx = np.unique(t_s, return_index=True)
    ev_at_t = np.add.reduceat(e_s, idx)
    at_risk = (n - idx).astype(np.float64)
    mask = ev_at_t > 0
    if not np.any(mask):
        return np.array([float(uniq_t[-1])], dtype=np.float64), np.array([1.0], dtype=np.float64)
    u_t = uniq_t[mask]
    surv = np.cumprod(1.0 - ev_at_t[mask] / at_risk[mask])
    return u_t.astype(np.float64), surv.astype(np.float64)


def _km_surv_at(u_t: np.ndarray, surv: np.ndarray, x: float) -> float:
    """Evaluate S_KM(x) = P(T > x) in O(log n)."""
    pos = int(np.searchsorted(u_t, x, side="right")) - 1
    if pos < 0:
        return 1.0
    return float(surv[pos])


def _km_quantile(u_t: np.ndarray, surv: np.ndarray, q: float) -> float:
    """Find smallest u_t where 1 - S_KM(u_t) >= q."""
    target_s = 1.0 - q
    pos = int(np.searchsorted(-surv, -target_s, side="left"))
    if pos >= len(u_t):
        return float(u_t[-1])
    return float(u_t[pos])


def _km_mean(t: np.ndarray, event: np.ndarray) -> float:
    """Estimate E[T] via step integral of S_KM(t)."""
    u_t, surv = _km_curve(t, event)
    if len(u_t) == 0:
        return float(np.mean(t))
    t0 = max(0.0, float(u_t[0]))
    if len(u_t) == 1:
        return t0
    dt = np.diff(u_t)
    return float(t0 + np.sum(surv[:-1] * dt))


class BufferedObjective(ExactObjective):
    """ExactObjective generalized with per-provider safety targets (target_on_g, target_sev_g)."""

    def __init__(
        self,
        g: np.ndarray,
        y: np.ndarray,
        b: np.ndarray,
        e: np.ndarray,
        target_on: Optional[Dict[str, float]] = None,
        target_sev: Optional[Dict[str, float]] = None,
        penalty_scale: float = 500.0,
        epsilon: float = 1e-6,
    ):
        super().__init__(g, y, b, e, epsilon=epsilon)
        self.target_on = target_on or {}
        self.target_sev = target_sev or {}
        self.penalty_scale = float(penalty_scale)

    def stats(self, k: str, d: float):
        a = self.groups[k]
        j = np.searchsorted(a["h"], d, side="right")
        tsum = a["bsum"] + a["n"] * d + (a["prefix"][-1] - a["prefix"][j]) - (a["n"] - j) * d
        counts = {}
        tolerance = 16 * np.finfo(float).eps * (a["scale"] + abs(d) + 24)
        for name in ["on", "sev"]:
            thresholds = a[name]
            left = np.searchsorted(thresholds, d - tolerance, side="left")
            right = np.searchsorted(thresholds, d + tolerance, side="right")
            yy, bb, ll = (v[left:right] for v in a[name + "_values"])
            tt = np.maximum(bb + d, ll)
            if name == "on":
                counts[name] = left + int((yy <= tt).sum())
            else:
                counts[name] = len(thresholds) - right + int((yy - tt > 24).sum())
        r = (a["always"] + counts["on"]) / a["n"]
        s = counts["sev"] / a["n"]
        t_on = self.target_on.get(k, 0.90)
        t_sev = self.target_sev.get(k, 0.03)
        return (
            tsum,
            self.penalty_scale * max(t_on - r, 0.0),
            self.penalty_scale * max(s - t_sev, 0.0),
        )


class WeightedBufferedObjective:
    """Fast O(log n) sample-weighted buffered objective for time-decayed Track F calibration."""

    def __init__(
        self,
        g: np.ndarray,
        y: np.ndarray,
        b: np.ndarray,
        e: np.ndarray,
        weights: np.ndarray,
        target_on: Optional[Dict[str, float]] = None,
        target_sev: Optional[Dict[str, float]] = None,
        penalty_scale: float = 500.0,
        epsilon: float = 1e-6,
    ):
        g = np.asarray(g, str)
        y = np.asarray(y, float)
        b = np.asarray(b, float)
        floor = np.asarray(e, float) + epsilon
        w = np.asarray(weights, float)
        if not len(y) or not all(np.isfinite(v).all() for v in [y, b, floor, w]):
            raise ValueError("Invalid weighted calibration data")
        self.w_sum = float(w.sum())
        self.y_wsum = float(np.dot(w, y))
        self.target_on = target_on or {}
        self.target_sev = target_sev or {}
        self.penalty_scale = float(penalty_scale)
        self.groups = {}
        for k in sorted(set(g)):
            mask = g == k
            yi, bi, li, wi = y[mask], b[mask], floor[mask], w[mask]
            wg = float(wi.sum())
            hi = li - bi
            ho = np.argsort(hi)
            h_s = hi[ho]
            wh_s = wi[ho]
            a = {
                "n": int(mask.sum()),
                "w_sum": wg,
                "bw_sum": float(np.dot(wi, bi)),
                "h": h_s,
                "w_prefix": np.r_[0.0, np.cumsum(wh_s)],
                "wh_prefix": np.r_[0.0, np.cumsum(wh_s * h_s)],
                "always_w": float(wi[yi <= li].sum()),
            }
            for name, elig, shift in [("on", yi > li, 0.0), ("sev", yi - li > 24.0, 24.0)]:
                thr = (yi - bi - shift)[elig]
                we = wi[elig]
                ord_i = np.argsort(thr)
                a[name] = thr[ord_i]
                a[name + "_w_prefix"] = np.r_[0.0, np.cumsum(we[ord_i])]
                a[name + "_w_total"] = float(we.sum())
            self.groups[k] = a

    def stats(self, k: str, d: float):
        a = self.groups[k]
        j = int(np.searchsorted(a["h"], d, side="right"))
        w_low = a["w_prefix"][j]
        wh_high = a["wh_prefix"][-1] - a["wh_prefix"][j]
        tsum = a["bw_sum"] + w_low * d + wh_high

        j_on = int(np.searchsorted(a["on"], d, side="right"))
        w_on = a["always_w"] + a["on_w_prefix"][j_on]
        j_sev = int(np.searchsorted(a["sev"], d, side="right"))
        w_sev = a["sev_w_total"] - a["sev_w_prefix"][j_sev]

        r = w_on / a["w_sum"]
        s = w_sev / a["w_sum"]
        t_on = self.target_on.get(k, 0.90)
        t_sev = self.target_sev.get(k, 0.03)
        return (
            tsum,
            self.penalty_scale * max(t_on - r, 0.0),
            self.penalty_scale * max(s - t_sev, 0.0),
        )

    def score(self, offsets: Dict[str, float]) -> float:
        stats = [self.stats(k, offsets[k]) for k in self.groups]
        me = abs((sum(x[0] for x in stats) - self.y_wsum) / self.w_sum)
        return float(me + sum(x[1] + x[2] for x in stats))


class CensoredBufferedObjective:
    """Strictly-causal Kaplan-Meier right-censored buffered objective for Track S.

    Uses ONLY information known at cutoff C:
      - obs_t[i] = y_total_hours[i] if sign_time[i] < C else (C - pay_time[i])_hours
      - event[i] = 1 if sign_time[i] < C else 0
    Evaluates unbiased r_g(d) = 1 - S_KM(d) and s_g(d) = S_KM(d + 24) in O(log n).
    """

    def __init__(
        self,
        g: np.ndarray,
        obs_t: np.ndarray,
        event: np.ndarray,
        b: np.ndarray,
        e: np.ndarray,
        target_on: Optional[Dict[str, float]] = None,
        target_sev: Optional[Dict[str, float]] = None,
        penalty_scale: float = 500.0,
        epsilon: float = 1e-6,
    ):
        g = np.asarray(g, str)
        obs_t = np.asarray(obs_t, float)
        event = np.asarray(event, int)
        b = np.asarray(b, float)
        floor = np.asarray(e, float) + epsilon
        if not len(obs_t) or not all(np.isfinite(v).all() for v in [obs_t, b, floor]):
            raise ValueError("Invalid censored calibration data")
        self.n = len(obs_t)
        self.target_on = target_on or {}
        self.target_sev = target_sev or {}
        self.penalty_scale = float(penalty_scale)
        self.groups = {}
        y_sum_est = 0.0
        for k in sorted(set(g)):
            mask = g == k
            ti = obs_t[mask]
            evi = event[mask]
            bi = b[mask]
            li = floor[mask]
            hi = np.sort(li - bi)
            zi = ti - bi
            u_z, surv_z = _km_curve(zi, evi)
            y_mean_k = _km_mean(ti, evi)
            y_sum_est += y_mean_k * int(mask.sum())
            self.groups[k] = {
                "n": int(mask.sum()),
                "bsum": float(bi.sum()),
                "h": hi,
                "prefix": np.r_[0.0, np.cumsum(hi)],
                "u_z": u_z,
                "surv_z": surv_z,
            }
        self.y_sum = float(y_sum_est)

    def start_offset(self, k: str) -> float:
        a = self.groups[k]
        t_on = min(0.995, max(0.50, self.target_on.get(k, 0.90)))
        t_sev = min(0.995, max(0.50, 1.0 - self.target_sev.get(k, 0.03)))
        q_on = _km_quantile(a["u_z"], a["surv_z"], t_on)
        q_sev = _km_quantile(a["u_z"], a["surv_z"], t_sev) - 24.0
        return max(q_on, q_sev)

    def stats(self, k: str, d: float):
        a = self.groups[k]
        j = int(np.searchsorted(a["h"], d, side="right"))
        tsum = a["bsum"] + a["n"] * d + (a["prefix"][-1] - a["prefix"][j]) - (a["n"] - j) * d
        r = 1.0 - _km_surv_at(a["u_z"], a["surv_z"], d)
        s = _km_surv_at(a["u_z"], a["surv_z"], d + 24.0)
        t_on = self.target_on.get(k, 0.90)
        t_sev = self.target_sev.get(k, 0.03)
        return (
            tsum,
            self.penalty_scale * max(t_on - r, 0.0),
            self.penalty_scale * max(s - t_sev, 0.0),
        )

    def score(self, offsets: Dict[str, float]) -> float:
        stats = [self.stats(k, offsets[k]) for k in self.groups]
        me = abs((sum(x[0] for x in stats) - self.y_sum) / self.n)
        return float(me + sum(x[1] + x[2] for x in stats))


def compute_asymmetric_targets(
    provider_shares: Dict[str, float],
    base_margin_on: float = 0.004,
    base_margin_sev: float = 0.0025,
    small_boost_scale: float = 0.0022,
    max_margin_on: float = 0.040,
    max_margin_sev: float = 0.018,
    use_drift_vol: bool = True,
) -> Tuple[Dict[str, float], Dict[str, float]]:
    """Compute volume-share- and drift-volatility-aware target (ontime, severe) thresholds."""
    target_on: Dict[str, float] = {}
    target_sev: Dict[str, float] = {}
    for k, w in provider_shares.items():
        w_eff = max(float(w), 0.004)
        inv_sqrt = 1.0 / math.sqrt(w_eff)
        vol_mult = (PROVIDER_DRIFT_VOL.get(k, 20.0) / 20.0) if use_drift_vol else 1.0
        vol_mult = min(1.5, max(1.0, vol_mult))
        extra = small_boost_scale * max(0.0, inv_sqrt - 1.4) * vol_mult
        m_on = min(max_margin_on, base_margin_on + extra)
        m_sev = min(max_margin_sev, base_margin_sev + 0.55 * extra)
        target_on[k] = 0.90 + m_on
        target_sev[k] = max(0.005, 0.03 - m_sev)
    return target_on, target_sev


def _coordinate_descent(obj, keys, eligible, starts, fallback) -> Tuple[Dict[str, float], float]:
    best_score = float("inf")
    best_ds = starts.copy()
    for init_name in ("shrunk_quantile", "zero"):
        initial = {
            k: (starts[k] if init_name == "shrunk_quantile" else (0.0 if k in eligible else fallback))
            for k in keys
        }
        ds = initial.copy()
        stages = [
            (80.0, 2.0, 2, True),
            (10.0, 0.5, 2, False),
            (2.0, 0.1, 1, False),
        ]
        for radius, step, passes, coarse in stages:
            for _ in range(passes):
                for k in eligible:
                    center = initial[k] if coarse else ds[k]
                    vals = np.arange(center - radius, center + radius + step / 2, step).tolist()
                    vals.append(ds[k])
                    if coarse:
                        vals.extend([0.0, initial[k]])
                    best_k_score = float("inf")
                    best_k_val = ds[k]
                    for v in sorted(set(vals)):
                        trial = dict(ds)
                        trial[k] = v
                        sc = obj.score(trial)
                        if sc < best_k_score:
                            best_k_score = sc
                            best_k_val = v
                    ds[k] = best_k_val
        sc_final = float(obj.score(ds))
        if sc_final < best_score:
            best_score = sc_final
            best_ds = ds.copy()
    return best_ds, best_score


class AsymmetricJointCalibrator:
    """Coordinate-descent joint calibrator supporting exact, weighted, and KM right-censored modes."""

    def __init__(
        self,
        target_on: Optional[Dict[str, float]] = None,
        target_sev: Optional[Dict[str, float]] = None,
        min_count: int = 100,
        shrink_strength: float = 500.0,
        epsilon: float = 1e-6,
    ):
        self.target_on = target_on or {}
        self.target_sev = target_sev or {}
        self.min_count = min_count
        self.shrink_strength = shrink_strength
        self.epsilon = epsilon
        self.offsets: Dict[str, float] = {}
        self.fallback: float = 0.0

    def _start_offset(self, z: np.ndarray, t_on: float, t_sev: float) -> float:
        q_on = empirical_quantile(z, min(0.995, max(0.50, t_on)))
        q_sev = empirical_quantile(z, min(0.995, max(0.50, 1.0 - t_sev))) - 24.0
        return max(q_on, q_sev)

    def fit(
        self,
        g: np.ndarray,
        y: np.ndarray,
        b: np.ndarray,
        e: np.ndarray,
        event: Optional[np.ndarray] = None,
        sample_weight: Optional[np.ndarray] = None,
    ) -> "AsymmetricJointCalibrator":
        g = np.asarray(g, str)
        y = np.asarray(y, float)
        b = np.asarray(b, float)
        e = np.asarray(e, float)

        if event is not None:
            ev = np.asarray(event, int)
            u_all, s_all = _km_curve(y - b, ev)
            self.fallback = max(
                _km_quantile(u_all, s_all, 0.905),
                _km_quantile(u_all, s_all, 0.973) - 24.0,
            )
            obj = CensoredBufferedObjective(
                g, y, ev, b, e,
                target_on=self.target_on,
                target_sev=self.target_sev,
                epsilon=self.epsilon,
            )
            keys = sorted(obj.groups)
            counts = {k: int((g == k).sum()) for k in keys}
            eligible = [k for k in keys if counts[k] >= self.min_count]
            starts = {}
            for k in keys:
                if k in eligible:
                    raw = obj.start_offset(k)
                    starts[k] = (counts[k] * raw + self.shrink_strength * self.fallback) / (counts[k] + self.shrink_strength)
                else:
                    starts[k] = self.fallback
        else:
            z = y - b
            self.fallback = self._start_offset(z, 0.905, 0.027)
            if sample_weight is not None:
                obj = WeightedBufferedObjective(
                    g, y, b, e, sample_weight,
                    target_on=self.target_on,
                    target_sev=self.target_sev,
                    epsilon=self.epsilon,
                )
            else:
                obj = BufferedObjective(
                    g, y, b, e,
                    target_on=self.target_on,
                    target_sev=self.target_sev,
                    epsilon=self.epsilon,
                )
            keys = sorted(obj.groups)
            counts = {k: int((g == k).sum()) for k in keys}
            eligible = [k for k in keys if counts[k] >= self.min_count]
            starts = {}
            for k in keys:
                if k in eligible:
                    t_on = self.target_on.get(k, 0.90)
                    t_sev = self.target_sev.get(k, 0.03)
                    raw = self._start_offset(z[g == k], t_on, t_sev)
                    starts[k] = (counts[k] * raw + self.shrink_strength * self.fallback) / (counts[k] + self.shrink_strength)
                else:
                    starts[k] = self.fallback

        self.offsets, _ = _coordinate_descent(obj, keys, eligible, starts, self.fallback)
        return self

    def predict(
        self,
        g: np.ndarray,
        b: np.ndarray,
        e: np.ndarray,
        override_offsets: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        g_arr = np.asarray(g, str)
        b_arr = np.asarray(b, float)
        e_arr = np.asarray(e, float)
        if override_offsets is not None:
            offs = np.asarray(override_offsets, float)
        else:
            offs = np.array([self.offsets.get(str(k), self.fallback) for k in g_arr], dtype=float)
        return np.maximum(b_arr + offs, e_arr + self.epsilon)


class SpreadAwareAsymmetricCalibrator:
    """Lagrangian intra-provider tail-risk calibrator:
      T_i = max(e_i + eps, b_i + alpha_g * (spread_i - med_spread_g) + d_g)

    Optimizes alpha_g ONLY on large providers (share >= min_share_for_spread) over a
    regularized grid to harvest ME savings from pooled 3% severe-delay budgets while
    keeping alpha_g = 0 on small/volatile providers.
    """

    def __init__(
        self,
        target_on: Optional[Dict[str, float]] = None,
        target_sev: Optional[Dict[str, float]] = None,
        alpha_grid: Tuple[float, ...] = (-0.30, -0.25, -0.20, -0.15, -0.10, -0.05, 0.0, 0.05),
        min_share_for_spread: float = 0.05,
        alpha_l2_reg: float = 2.0,
        min_count: int = 100,
        shrink_strength: float = 500.0,
        epsilon: float = 1e-6,
    ):
        self.target_on = target_on or {}
        self.target_sev = target_sev or {}
        self.alpha_grid = alpha_grid
        self.min_share_for_spread = min_share_for_spread
        self.alpha_l2_reg = alpha_l2_reg
        self.min_count = min_count
        self.shrink_strength = shrink_strength
        self.epsilon = epsilon
        self.alphas: Dict[str, float] = {}
        self.med_spread: Dict[str, float] = {}
        self.inner: Optional[AsymmetricJointCalibrator] = None

    def fit(
        self,
        g: np.ndarray,
        y: np.ndarray,
        b: np.ndarray,
        spread: np.ndarray,
        e: np.ndarray,
        event: Optional[np.ndarray] = None,
        sample_weight: Optional[np.ndarray] = None,
    ) -> "SpreadAwareAsymmetricCalibrator":
        g = np.asarray(g, str)
        y = np.asarray(y, float)
        b = np.asarray(b, float)
        sp = np.asarray(spread, float)
        e = np.asarray(e, float)
        n_total = float(len(g))
        keys = sorted(str(x) for x in set(g))

        self.med_spread = {k: float(np.median(sp[g == k])) for k in keys}
        self.alphas = {k: 0.0 for k in keys}

        for k in keys:
            mask = g == k
            share_k = float(mask.sum()) / n_total
            if share_k < self.min_share_for_spread:
                continue
            yk, bk, spk, ek = y[mask], b[mask], sp[mask] - self.med_spread[k], e[mask]
            evk = event[mask] if event is not None else None
            wk = sample_weight[mask] if sample_weight is not None else None
            gk = np.full(len(yk), k, dtype=f"<U{len(k)}")
            best_a = 0.0
            best_val = float("inf")
            for a in self.alpha_grid:
                b_adj = np.maximum(bk + a * spk, ek + self.epsilon)
                cal = AsymmetricJointCalibrator(
                    target_on={k: self.target_on.get(k, 0.90)},
                    target_sev={k: self.target_sev.get(k, 0.03)},
                    min_count=1,
                    shrink_strength=0.0,
                    epsilon=self.epsilon,
                ).fit(gk, yk, b_adj, ek, event=evk, sample_weight=wk)
                d_k = cal.offsets[k]
                if evk is not None:
                    obj_k = CensoredBufferedObjective(
                        gk, yk, evk, b_adj, ek,
                        target_on={k: self.target_on.get(k, 0.90)},
                        target_sev={k: self.target_sev.get(k, 0.03)},
                        epsilon=self.epsilon,
                    )
                    tsum, pon, psev = obj_k.stats(k, d_k)
                    val = share_k * (tsum / len(yk)) + pon + psev + self.alpha_l2_reg * (a * a)
                elif wk is not None:
                    obj_k = WeightedBufferedObjective(
                        gk, yk, b_adj, ek, wk,
                        target_on={k: self.target_on.get(k, 0.90)},
                        target_sev={k: self.target_sev.get(k, 0.03)},
                        epsilon=self.epsilon,
                    )
                    tsum, pon, psev = obj_k.stats(k, d_k)
                    val = share_k * (tsum / obj_k.w_sum) + pon + psev + self.alpha_l2_reg * (a * a)
                else:
                    obj_k = BufferedObjective(
                        gk, yk, b_adj, ek,
                        target_on={k: self.target_on.get(k, 0.90)},
                        target_sev={k: self.target_sev.get(k, 0.03)},
                        epsilon=self.epsilon,
                    )
                    tsum, pon, psev = obj_k.stats(k, d_k)
                    val = share_k * (tsum / len(yk)) + pon + psev + self.alpha_l2_reg * (a * a)
                if val < best_val:
                    best_val = val
                    best_a = a
            self.alphas[k] = best_a

        b_all_adj = self._adjust_base(g, b, sp, e)
        self.inner = AsymmetricJointCalibrator(
            target_on=self.target_on,
            target_sev=self.target_sev,
            min_count=self.min_count,
            shrink_strength=self.shrink_strength,
            epsilon=self.epsilon,
        ).fit(g, y, b_all_adj, e, event=event, sample_weight=sample_weight)
        return self

    def _adjust_base(self, g: np.ndarray, b: np.ndarray, spread: np.ndarray, e: np.ndarray) -> np.ndarray:
        g_arr = np.asarray(g, str)
        b_arr = np.asarray(b, float)
        sp_arr = np.asarray(spread, float)
        e_arr = np.asarray(e, float)
        out = b_arr.copy()
        for k, a in self.alphas.items():
            if abs(a) < 1e-12:
                continue
            mask = g_arr == k
            if np.any(mask):
                out[mask] = np.maximum(
                    b_arr[mask] + a * (sp_arr[mask] - self.med_spread.get(k, 0.0)),
                    e_arr[mask] + self.epsilon,
                )
        return out

    @property
    def offsets(self) -> Dict[str, float]:
        return self.inner.offsets if self.inner is not None else {}

    def predict(
        self,
        g: np.ndarray,
        b: np.ndarray,
        spread: np.ndarray,
        e: np.ndarray,
        override_offsets: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        assert self.inner is not None
        b_adj = self._adjust_base(g, b, spread, e)
        return self.inner.predict(g, b_adj, e, override_offsets=override_offsets)


def evaluate_predictions(g: np.ndarray, y: np.ndarray, t: np.ndarray) -> Dict:
    """Wrapper around exact official_metrics returning clean dict with penalties breakdown."""
    return official_metrics(g, y, t)


# =============================================================================
# V3 First-Principles Calibrators:
#   1. StochasticDriftCalibrator (Upgrade 2 & 5: Expected-Score under Drift)
#   2. LagrangianCDFCalibrator   (Upgrade 1 + 2: Exact Parcel-Level KKT T_i*)
# =============================================================================

# 9-point skewed drift quadrature (V3 legacy; mean=+0.274, captures positive shock tails)
DEFAULT_DRIFT_Z = np.array([-1.40, -0.90, -0.45, 0.00, 0.35, 0.75, 1.15, 1.60, 2.15], dtype=np.float64)
DEFAULT_DRIFT_P = np.array([0.04, 0.08, 0.14, 0.22, 0.18, 0.14, 0.10, 0.06, 0.04], dtype=np.float64)

# V4 H2: Zero-mean unit-variance symmetric 9-point quadrature (eliminates +0.274*sigma positive bias)
_Z_SYM_RAW = np.array([-1.80, -1.30, -0.85, -0.40, 0.00, 0.40, 0.85, 1.30, 1.80], dtype=np.float64)
ZERO_MEAN_SYM_P = np.array([0.04, 0.08, 0.13, 0.16, 0.18, 0.16, 0.13, 0.08, 0.04], dtype=np.float64)
ZERO_MEAN_SYM_Z = (_Z_SYM_RAW / np.sqrt(np.dot(_Z_SYM_RAW ** 2, ZERO_MEAN_SYM_P))).astype(np.float64)

# V4 H2 alt: Zero-mean unit-variance mild right-skew 9-point quadrature
_Z_ZSK_CENTERED = DEFAULT_DRIFT_Z - float(np.dot(DEFAULT_DRIFT_Z, DEFAULT_DRIFT_P))
ZERO_MEAN_SKEW_P = DEFAULT_DRIFT_P.copy()
ZERO_MEAN_SKEW_Z = (_Z_ZSK_CENTERED / np.sqrt(np.dot(_Z_ZSK_CENTERED ** 2, ZERO_MEAN_SKEW_P))).astype(np.float64)

DRIFT_QUADRATURES: Dict[str, Tuple[np.ndarray, np.ndarray]] = {
    "skew_v3": (DEFAULT_DRIFT_Z, DEFAULT_DRIFT_P),
    "sym0": (ZERO_MEAN_SYM_Z, ZERO_MEAN_SYM_P),
    "zskew0": (ZERO_MEAN_SKEW_Z, ZERO_MEAN_SKEW_P),
}

# V4 H4: Relative KKT penalty fraction grids (scaled by 500.0 / share_k per provider)
V4_F_LAM_GRID: Tuple[float, ...] = (0.0, 0.05, 0.15, 0.30, 0.50, 0.80)
V4_F_MU_GRID: Tuple[float, ...] = (0.20, 0.40, 0.65, 0.90, 1.15, 1.50, 2.00)


def _weighted_quantile(vals: np.ndarray, weights: Optional[np.ndarray], q: float) -> float:
    if weights is None:
        return float(empirical_quantile(vals, q))
    order = np.argsort(vals)
    v = vals[order]
    w = weights[order]
    cdf = np.cumsum(w) / max(float(w.sum()), 1e-12)
    pos = int(np.searchsorted(cdf, q, side="left"))
    return float(v[min(pos, len(v) - 1)])


def estimate_causal_res_drift_vol(
    track: str,
    cutoff_c: str,
    raw_db_path,
    prior_vol: float = 12.0,
) -> Dict[str, float]:
    """V4 H2: Strictly causal (< cutoff_c) 5-day P97 drift std of channel-centered remaining_hours.

    Removes explained channel-mix variation from raw y_total_hours drift, eliminating the
    27%-88% volatility overestimation on large providers (LSP_0006/0007/0002).
    """
    import duckdb
    import pandas as pd

    con = duckdb.connect(str(raw_db_path), read_only=True)
    try:
        if track == "F":
            cond = (
                f"pay_time >= TIMESTAMP '2026-08-01' AND pay_time < TIMESTAMP '{cutoff_c}' "
                f"AND CAST(pay_time AS DATE) != DATE '2026-08-31'"
            )
            tcol = "pay_time"
        elif track == "S":
            cond = (
                f"issue_time >= TIMESTAMP '2026-08-01' AND issue_time < TIMESTAMP '{cutoff_c}' - INTERVAL 14 DAY "
                f"AND sign_time < TIMESTAMP '{cutoff_c}' AND CAST(pay_time AS DATE) != DATE '2026-08-31'"
            )
            tcol = "issue_time"
        else:
            raise ValueError(f"Unknown track={track}")
        q = f"""
        WITH base AS (
            SELECT lgs_company_nm AS lsp, shpp_chnl, CAST({tcol} AS DATE) AS d, remaining_hours
            FROM train WHERE {cond}
        ),
        ch_base AS (
            SELECT shpp_chnl, QUANTILE_CONT(remaining_hours, 0.97) AS ch_p97
            FROM base GROUP BY 1
        ),
        res AS (
            SELECT b.lsp, b.d, b.remaining_hours - c.ch_p97 AS res_h
            FROM base b JOIN ch_base c USING (shpp_chnl)
        ),
        dates AS (
            SELECT DISTINCT d AS d_end FROM res
        ),
        win AS (
            SELECT r.lsp, dt.d_end,
                   QUANTILE_CONT(r.res_h, 0.97) AS res_p97
            FROM dates dt
            JOIN res r ON r.d > dt.d_end - INTERVAL 5 DAY AND r.d <= dt.d_end
            GROUP BY 1, 2
            HAVING COUNT(*) >= 100 AND COUNT(DISTINCT r.d) >= 4
        ),
        diffs AS (
            SELECT w1.lsp, w1.res_p97 - w2.res_p97 AS d_p97
            FROM win w1
            JOIN win w2 ON w1.lsp = w2.lsp AND w1.d_end = w2.d_end + INTERVAL 5 DAY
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
        if pd.notna(row["std_d"]):
            n_eff = n_d / 5.0
            sd = float(row["std_d"])
        else:
            n_eff = 0.0
            sd = prior_vol
        vol = (n_eff * sd + 3.0 * prior_vol) / (n_eff + 3.0)
        out[str(row["lsp"])] = round(float(np.clip(vol, 6.0, 35.0)), 2)
    return out


def _eval_group_expected_loss(
    obj,
    k: str,
    d: float,
    share_k: float,
    drift_vals: np.ndarray,
    drift_probs: np.ndarray,
    is_weighted: bool = False,
) -> float:
    """Compute exact Bayes-optimal expected objective contribution of provider k at offset d:
      E[Loss_k(d)] = share_k * E[T_k(d)] + sum_s p_s * (Pen_on(d - delta_s) + Pen_sev(d - delta_s))
    """
    tsum, _, _ = obj.stats(k, d)
    denom = obj.groups[k]["w_sum"] if is_weighted else obj.groups[k]["n"]
    me_part = share_k * (tsum / max(float(denom), 1e-12))
    exp_pen = 0.0
    for delta, prob in zip(drift_vals, drift_probs):
        _, pon, psev = obj.stats(k, d - float(delta))
        exp_pen += float(prob) * (pon + psev)
    return float(me_part + exp_pen)


def _optimize_group_stochastic_d(
    obj,
    k: str,
    share_k: float,
    drift_vals: np.ndarray,
    drift_probs: np.ndarray,
    start_d: float,
    is_weighted: bool = False,
) -> Tuple[float, float]:
    """3-stage 1D global search for exact Bayes-optimal offset d_k* under drift quadrature."""
    best_d = float(start_d)
    best_val = _eval_group_expected_loss(obj, k, best_d, share_k, drift_vals, drift_probs, is_weighted)
    for radius, step in ((80.0, 2.0), (10.0, 0.5), (2.0, 0.1)):
        center = best_d
        grid = np.arange(center - radius, center + radius + step / 2.0, step)
        for v in grid:
            val = _eval_group_expected_loss(obj, k, float(v), share_k, drift_vals, drift_probs, is_weighted)
            if val < best_val:
                best_val = val
                best_d = float(v)
    return best_d, best_val


class StochasticDriftCalibrator:
    """V3 Upgrade 2: Expected-Score Calibration under Future Regime Drift.

    Replaces all ad-hoc margin_on / margin_sev / vol_mult / penalty_scale heuristics with
    exact Bayes-optimal expected-loss minimization over real-world drift quadrature:
      min_{d_g} w_g * mean(T_g(d_g)) + E_{Delta_g}[500*max(0, 0.90-r_g) + 500*max(0, s_g-0.03)]

    Supports both Track F (exact / time-weighted) and Track S (strictly causal Kaplan-Meier).
    """

    def __init__(
        self,
        provider_shares: Dict[str, float],
        drift_scale: float = 1.0,
        drift_vol_map: Optional[Dict[str, float]] = None,
        drift_mode: str = "skew_v3",
        emp_start_d: bool = False,
        epsilon: float = 1e-6,
    ):
        if drift_mode not in DRIFT_QUADRATURES:
            raise ValueError(f"Unknown drift_mode={drift_mode}; expected one of {list(DRIFT_QUADRATURES)}")
        self.provider_shares = provider_shares
        self.drift_scale = float(drift_scale)
        self.drift_vol_map = drift_vol_map or PROVIDER_DRIFT_VOL
        self.drift_mode = drift_mode
        self.emp_start_d = bool(emp_start_d)
        self.epsilon = epsilon
        self.offsets: Dict[str, float] = {}
        self.fallback: float = 0.0

    def fit(
        self,
        g: np.ndarray,
        y: np.ndarray,
        b: np.ndarray,
        e: np.ndarray,
        event: Optional[np.ndarray] = None,
        sample_weight: Optional[np.ndarray] = None,
    ) -> "StochasticDriftCalibrator":
        g = np.asarray(g, str)
        y = np.asarray(y, float)
        b = np.asarray(b, float)
        e = np.asarray(e, float)

        is_weighted = False
        if event is not None:
            ev = np.asarray(event, int)
            obj = CensoredBufferedObjective(g, y, ev, b, e, epsilon=self.epsilon)
            u_all, s_all = _km_curve(y - b, ev)
            self.fallback = max(_km_quantile(u_all, s_all, 0.91), _km_quantile(u_all, s_all, 0.975) - 24.0)
        elif sample_weight is not None:
            obj = WeightedBufferedObjective(g, y, b, e, sample_weight, epsilon=self.epsilon)
            is_weighted = True
            z = y - b
            self.fallback = max(empirical_quantile(z, 0.91), empirical_quantile(z, 0.975) - 24.0)
        else:
            obj = BufferedObjective(g, y, b, e, epsilon=self.epsilon)
            z = y - b
            self.fallback = max(empirical_quantile(z, 0.91), empirical_quantile(z, 0.975) - 24.0)

        drift_z, drift_p = DRIFT_QUADRATURES[self.drift_mode]
        self.offsets = {}
        for k in sorted(obj.groups):
            share_k = float(self.provider_shares.get(k, obj.groups[k]["n"] / len(g)))
            sigma_k = float(self.drift_vol_map.get(k, 20.0)) * self.drift_scale
            drift_vals = drift_z * sigma_k
            if event is not None:
                start_d = obj.start_offset(k)
            elif self.emp_start_d:
                mk = g == k
                zk = y[mk] - b[mk]
                wk = sample_weight[mk] if sample_weight is not None else None
                start_d = max(_weighted_quantile(zk, wk, 0.905), _weighted_quantile(zk, wk, 0.972) - 24.0)
            else:
                start_d = 0.0
            d_star, _ = _optimize_group_stochastic_d(
                obj, k, share_k, drift_vals, drift_p, start_d, is_weighted=is_weighted
            )
            self.offsets[k] = d_star
        return self

    def predict(
        self,
        g: np.ndarray,
        b: np.ndarray,
        e: np.ndarray,
        override_offsets: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        g_arr = np.asarray(g, str)
        b_arr = np.asarray(b, float)
        e_arr = np.asarray(e, float)
        if override_offsets is not None:
            offs = np.asarray(override_offsets, float)
        else:
            offs = np.array([self.offsets.get(str(k), self.fallback) for k in g_arr], dtype=float)
        return np.maximum(b_arr + offs, e_arr + self.epsilon)


def _extend_cdf_knots(
    cdf_alphas: np.ndarray,
    cdf_total: np.ndarray,
    e: np.ndarray,
    epsilon: float = 1e-6,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extend K predicted quantile knots with lower (0.10) & upper (0.995) linear tail knots."""
    a = np.asarray(cdf_alphas, dtype=np.float64)
    q = np.asarray(cdf_total, dtype=np.float64)
    floor = np.asarray(e, dtype=np.float64) + epsilon
    # Lower knot at 0.10
    q_low = np.maximum(floor, q[:, 0] - 1.2 * np.maximum(q[:, 1] - q[:, 0], 1.0))
    # Upper knot at 0.995 (smooth tail extrapolation)
    tail_step = np.maximum(q[:, -1] - q[:, -2], 2.0)
    q_high = q[:, -1] + 1.4 * tail_step
    ext_a = np.concatenate(([0.10], a, [0.995]))
    ext_q = np.column_stack([q_low, q, q_high])
    # Ensure strict non-decreasing knots per row
    ext_q = np.maximum.accumulate(ext_q, axis=1)
    return ext_a, ext_q


def _eval_pwl_cdf_batch(ext_a: np.ndarray, ext_q: np.ndarray, t_cand: np.ndarray) -> np.ndarray:
    """Vectorized evaluation of piecewise-linear CDF F_i(t_cand[i, c]) for shape (N, C).

    ext_a: (M,), ext_q: (N, M), t_cand: (N, C) -> returns F_val: (N, C) in [0, 1].
    """
    n, m = ext_q.shape
    c = t_cand.shape[1]
    out = np.zeros((n, c), dtype=np.float64)
    # Below first knot => 0, above last knot => 1
    out = np.where(t_cand >= ext_q[:, -1:], 1.0, out)
    for j in range(m - 1):
        ql = ext_q[:, j : j + 1]
        qr = ext_q[:, j + 1 : j + 2]
        al = ext_a[j]
        ar = ext_a[j + 1]
        in_seg = (t_cand >= ql) & (t_cand < qr)
        denom = np.maximum(qr - ql, 1e-6)
        val = al + (ar - al) * (t_cand - ql) / denom
        out = np.where(in_seg, val, out)
    return np.clip(out, 0.0, 1.0)


def solve_parcel_lagrangian(
    cdf_alphas: np.ndarray,
    cdf_total: np.ndarray,
    e: np.ndarray,
    lam_norm: float,
    mu_norm: float,
    epsilon: float = 1e-6,
) -> np.ndarray:
    """Exact vectorized parcel-level KKT optimizer for piecewise-linear CDF:
      T_i* = argmin_{T >= e_i + eps} { T + lam_norm * (1 - F_i(T)) + mu_norm * (1 - F_i(T + 24)) }

    Because J_i(T) is piecewise-linear, its exact global minimum ALWAYS occurs at one of
    the 2*M candidate breakpoints {q_{i,m}} U {q_{i,m} - 24}!
    """
    ext_a, ext_q = _extend_cdf_knots(cdf_alphas, cdf_total, e, epsilon=epsilon)
    floor = np.asarray(e, dtype=np.float64)[:, None] + epsilon
    # Exclude unlearned lower extrapolated knot q_low (col 0) and q_low - 24 from KKT candidates
    # while keeping full ext_a/ext_q for piecewise-linear CDF evaluation.
    learned_and_upper = ext_q[:, 1:]
    cand = np.concatenate([learned_and_upper, np.maximum(learned_and_upper - 24.0, floor)], axis=1)
    f_t = _eval_pwl_cdf_batch(ext_a, ext_q, cand)
    f_t24 = _eval_pwl_cdf_batch(ext_a, ext_q, cand + 24.0)
    obj = cand + float(lam_norm) * (1.0 - f_t) + float(mu_norm) * (1.0 - f_t24)
    best_idx = np.argmin(obj, axis=1)
    return cand[np.arange(len(e)), best_idx]


class LagrangianCDFCalibrator:
    """V3 Upgrade 1 + 2: Exact Parcel-Level 2-Multiplier Lagrangian + Stochastic Drift Calibration.

    For large providers (share >= min_share_for_lagrangian):
      1. Searches a compact 2D grid of normalized Lagrange multipliers (lam_g, mu_g) solving
         exact parcel-level T_i*(lam_g, mu_g) from each parcel's 6-knot conditional CDF.
      2. Evaluates each (lam_g, mu_g) under the exact Stochastic Drift Expected Objective
         (including optimal additive offset d_g*).
    For small providers (share < min_share_for_lagrangian):
      Uses base_total + StochasticDriftCalibrator d_g* (zero small-sample overfitting).
    """

    def __init__(
        self,
        provider_shares: Dict[str, float],
        drift_scale: float = 1.0,
        drift_vol_map: Optional[Dict[str, float]] = None,
        drift_mode: str = "skew_v3",
        min_share_for_lagrangian: float = 0.05,
        lam_grid: Tuple[float, ...] = (0.0, 50.0, 100.0, 200.0, 400.0, 700.0),
        mu_grid: Tuple[float, ...] = (200.0, 300.0, 450.0, 700.0, 1100.0, 1800.0),
        scaled_grid: bool = False,
        f_lam_grid: Tuple[float, ...] = V4_F_LAM_GRID,
        f_mu_grid: Tuple[float, ...] = V4_F_MU_GRID,
        emp_start_d: bool = False,
        epsilon: float = 1e-6,
    ):
        if drift_mode not in DRIFT_QUADRATURES:
            raise ValueError(f"Unknown drift_mode={drift_mode}; expected one of {list(DRIFT_QUADRATURES)}")
        self.provider_shares = provider_shares
        self.drift_scale = float(drift_scale)
        self.drift_vol_map = drift_vol_map or PROVIDER_DRIFT_VOL
        self.drift_mode = drift_mode
        self.min_share_for_lagrangian = min_share_for_lagrangian
        self.lam_grid = lam_grid
        self.mu_grid = mu_grid
        self.scaled_grid = bool(scaled_grid)
        self.f_lam_grid = f_lam_grid
        self.f_mu_grid = f_mu_grid
        self.emp_start_d = bool(emp_start_d)
        self.epsilon = epsilon
        self.multipliers: Dict[str, Optional[Tuple[float, float]]] = {}
        self.offsets: Dict[str, float] = {}
        self.fallback: float = 0.0

    def fit(
        self,
        g: np.ndarray,
        y: np.ndarray,
        b_base: np.ndarray,
        cdf_alphas: np.ndarray,
        cdf_total: np.ndarray,
        e: np.ndarray,
        event: Optional[np.ndarray] = None,
        sample_weight: Optional[np.ndarray] = None,
    ) -> "LagrangianCDFCalibrator":
        g = np.asarray(g, str)
        y = np.asarray(y, float)
        b_base = np.asarray(b_base, float)
        e = np.asarray(e, float)
        keys = sorted(str(x) for x in set(g))

        drift_z, drift_p = DRIFT_QUADRATURES[self.drift_mode]

        # Baseline fallback via StochasticDriftCalibrator on b_base
        base_cal = StochasticDriftCalibrator(
            provider_shares=self.provider_shares,
            drift_scale=self.drift_scale,
            drift_vol_map=self.drift_vol_map,
            drift_mode=self.drift_mode,
            emp_start_d=self.emp_start_d,
            epsilon=self.epsilon,
        ).fit(g, y, b_base, e, event=event, sample_weight=sample_weight)
        self.fallback = base_cal.fallback
        self.multipliers = {k: None for k in keys}
        self.offsets = dict(base_cal.offsets)

        for k in keys:
            mask = g == k
            share_k = float(self.provider_shares.get(k, float(mask.sum()) / len(g)))
            if share_k < self.min_share_for_lagrangian:
                continue

            yk, bk, ek = y[mask], b_base[mask], e[mask]
            cdf_k = cdf_total[mask]
            evk = event[mask] if event is not None else None
            wk = sample_weight[mask] if sample_weight is not None else None
            gk = np.full(len(yk), k, dtype=f"<U{len(k)}")
            sigma_k = float(self.drift_vol_map.get(k, 20.0)) * self.drift_scale
            drift_vals = drift_z * sigma_k
            is_w = (evk is None) and (wk is not None)

            def _make_obj(b_cand: np.ndarray):
                if evk is not None:
                    return CensoredBufferedObjective(gk, yk, evk, b_cand, ek, epsilon=self.epsilon)
                if wk is not None:
                    return WeightedBufferedObjective(gk, yk, b_cand, ek, wk, epsilon=self.epsilon)
                return BufferedObjective(gk, yk, b_cand, ek, epsilon=self.epsilon)

            # Evaluate baseline (None multiplier) expected loss
            obj_base = _make_obj(bk)
            best_d = self.offsets[k]
            best_val = _eval_group_expected_loss(obj_base, k, best_d, share_k, drift_vals, drift_p, is_w)
            best_pair: Optional[Tuple[float, float]] = None

            if self.scaled_grid:
                lam_vals = tuple(float(f) * 500.0 / share_k for f in self.f_lam_grid)
                mu_vals = tuple(float(f) * 500.0 / share_k for f in self.f_mu_grid)
            else:
                lam_vals = self.lam_grid
                mu_vals = self.mu_grid

            for lam in lam_vals:
                for mu in mu_vals:
                    if lam == 0.0 and mu == 0.0:
                        continue
                    b_lag = solve_parcel_lagrangian(cdf_alphas, cdf_k, ek, lam, mu, epsilon=self.epsilon)
                    obj_l = _make_obj(b_lag)
                    if evk is not None:
                        start_d = obj_l.start_offset(k)
                    elif self.emp_start_d:
                        z_l = yk - b_lag
                        start_d = max(_weighted_quantile(z_l, wk, 0.905), _weighted_quantile(z_l, wk, 0.972) - 24.0)
                    else:
                        start_d = 0.0
                    d_l, val_l = _optimize_group_stochastic_d(
                        obj_l, k, share_k, drift_vals, drift_p, start_d, is_weighted=is_w
                    )
                    if val_l < best_val:
                        best_val = val_l
                        best_d = d_l
                        best_pair = (float(lam), float(mu))

            self.multipliers[k] = best_pair
            self.offsets[k] = best_d
        return self

    def predict(
        self,
        g: np.ndarray,
        b_base: np.ndarray,
        cdf_alphas: np.ndarray,
        cdf_total: np.ndarray,
        e: np.ndarray,
        override_offsets: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        g_arr = np.asarray(g, str)
        b_out = np.asarray(b_base, float).copy()
        e_arr = np.asarray(e, float)
        for k, pair in self.multipliers.items():
            if pair is None:
                continue
            mask = g_arr == k
            if np.any(mask):
                b_out[mask] = solve_parcel_lagrangian(
                    cdf_alphas, cdf_total[mask], e_arr[mask], pair[0], pair[1], epsilon=self.epsilon
                )
        if override_offsets is not None:
            offs = np.asarray(override_offsets, float)
        else:
            offs = np.array([self.offsets.get(str(k), self.fallback) for k in g_arr], dtype=float)
        return np.maximum(b_out + offs, e_arr + self.epsilon)
