"""Statistical inference utilities for Neon Build Spec (document bootstrap, exact tests, censoring).

Implements:
- Document-level percentile bootstrap (1,000 resamples; never bootstraps over heads alone)
- Exact (n <= 8) and permutation (n > 8) Spearman rank correlation (Fix F4)
- OLS slope against ln(c) with document-bootstrap 95% intervals
- Censored-aware median for H2 (never imputes; returns defined=False if >= 50% censored on one side)
- Exact two-sided binomial sign test for D1 per-head lags
- Interval overlap and H1b/I6 same-change criterion helpers
"""

from __future__ import annotations

import itertools
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from scipy import stats as scipy_stats


def _to_finite_1d(arr: Sequence[float] | np.ndarray, name: str) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim != 1:
        raise ValueError(f"{name} must be 1D, got shape {a.shape}")
    if a.size == 0:
        raise ValueError(f"{name} must be non-empty")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} contains non-finite values")
    return a


def document_bootstrap_ci(
    values: np.ndarray | Sequence[Any],
    stat_fn: Callable[[np.ndarray], float] | None = None,
    n_resamples: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute a document-level percentile bootstrap confidence interval.

    Axis 0 of ``values`` MUST index documents (the independent resampling unit).
    Heads inside a model are never resampled independently.
    """
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim < 1 or arr.shape[0] < 1:
        raise ValueError(f"values must have at least 1 document along axis 0, got {arr.shape}")
    if n_resamples < 1:
        raise ValueError(f"n_resamples must be >= 1, got {n_resamples}")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")

    if stat_fn is None:
        stat_fn = lambda x: float(np.nanmean(x))

    n_docs = int(arr.shape[0])
    est = float(stat_fn(arr))
    if not math.isfinite(est):
        return {
            "estimate": None,
            "ci_low": None,
            "ci_high": None,
            "n_docs": n_docs,
            "n_resamples": int(n_resamples),
            "n_valid_resamples": 0,
            "alpha": float(alpha),
            "resampling_unit": "document",
            "defined": False,
        }

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_docs, size=(n_resamples, n_docs))
    boot_vals: list[float] = []
    for r in range(n_resamples):
        v = float(stat_fn(arr[idx[r]]))
        if math.isfinite(v):
            boot_vals.append(v)

    if not boot_vals:
        return {
            "estimate": est,
            "ci_low": None,
            "ci_high": None,
            "n_docs": n_docs,
            "n_resamples": int(n_resamples),
            "n_valid_resamples": 0,
            "alpha": float(alpha),
            "resampling_unit": "document",
            "defined": False,
        }

    boot_arr = np.asarray(boot_vals, dtype=np.float64)
    lo = float(np.percentile(boot_arr, 100.0 * (alpha / 2.0)))
    hi = float(np.percentile(boot_arr, 100.0 * (1.0 - alpha / 2.0)))
    return {
        "estimate": est,
        "ci_low": lo,
        "ci_high": hi,
        "n_docs": n_docs,
        "n_resamples": int(n_resamples),
        "n_valid_resamples": int(boot_arr.size),
        "alpha": float(alpha),
        "resampling_unit": "document",
        "defined": True,
    }


def _pearson_1d(a: np.ndarray, b: np.ndarray) -> float:
    ac = a - a.mean()
    bc = b - b.mean()
    denom = float(np.sqrt(np.dot(ac, ac) * np.dot(bc, bc)))
    if denom <= 1e-15:
        return 0.0
    return float(np.clip(np.dot(ac, bc) / denom, -1.0, 1.0))


def spearman_exact_or_perm(
    x: Sequence[float] | np.ndarray,
    y: Sequence[float] | np.ndarray,
    n_perm: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute Spearman rank correlation with exact (n <= 8) or permutation (n > 8) p-value.

    Implements Fix F4: never uses invalid normal/t-approximation p-values on tiny samples.
    For a 5-point strictly monotone series, returns exact two-sided p = 2 / 120 = 0.016667.
    """
    xv = _to_finite_1d(x, "x")
    yv = _to_finite_1d(y, "y")
    if xv.size != yv.size:
        raise ValueError(f"x and y must have equal length, got {xv.size} vs {yv.size}")
    n = int(xv.size)
    if n < 2:
        raise ValueError(f"Need at least 2 points for Spearman correlation, got {n}")

    rx = scipy_stats.rankdata(xv, method="average")
    ry = scipy_stats.rankdata(yv, method="average")
    rx_c = rx - rx.mean()
    ry_c = ry - ry.mean()
    denom = float(np.sqrt(np.dot(rx_c, rx_c) * np.dot(ry_c, ry_c)))

    if denom <= 1e-15:
        return {
            "rho": 0.0,
            "p_value": 1.0,
            "n": n,
            "method": "exact" if n <= 8 else "permutation",
            "descriptive_only": bool(n < 10),
        }

    rho_obs = float(np.clip(np.dot(rx_c, ry_c) / denom, -1.0, 1.0))
    abs_obs = abs(rho_obs)
    tol = 1e-12

    if n <= 8:
        # Exact two-sided enumeration over all n! permutations
        total = math.factorial(n)
        extreme = 0
        # Pre-normalize rx_c and ry_c for fast dot product
        u = rx_c / math.sqrt(float(np.dot(rx_c, rx_c)))
        v = ry_c / math.sqrt(float(np.dot(ry_c, ry_c)))
        for perm in itertools.permutations(v):
            r = float(sum(ui * vi for ui, vi in zip(u, perm)))
            if abs(r) >= abs_obs - tol:
                extreme += 1
        p_val = float(extreme / total)
        method = "exact"
    else:
        rng = np.random.default_rng(seed)
        u = rx_c / math.sqrt(float(np.dot(rx_c, rx_c)))
        v = ry_c / math.sqrt(float(np.dot(ry_c, ry_c)))
        # Vectorized chunked permutation test to keep memory tiny
        extreme = 0
        chunk = 2000
        done = 0
        while done < n_perm:
            cur = min(chunk, n_perm - done)
            # Generate random permutations by argsorting uniform noise
            order = np.argsort(rng.random((cur, n)), axis=1)
            v_perm = v[order]
            r_perm = np.abs(v_perm @ u)
            extreme += int(np.sum(r_perm >= abs_obs - tol))
            done += cur
        p_val = float((extreme + 1) / (n_perm + 1))
        method = "permutation"

    return {
        "rho": rho_obs,
        "p_value": p_val,
        "n": n,
        "method": method,
        "descriptive_only": bool(n < 10),
    }


def ols_slope_with_bootstrap(
    x_grid: Sequence[float] | np.ndarray,
    y_per_doc: np.ndarray,
    n_resamples: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, Any]:
    """Fit OLS slope of y against x_grid with a 95% document-bootstrap confidence interval.

    Args:
        x_grid: 1D array of shape (K,) (e.g. ln(c)).
        y_per_doc: 2D array of shape (n_docs, K) with per-document metric values.
    """
    xg = _to_finite_1d(x_grid, "x_grid")
    ym = np.asarray(y_per_doc, dtype=np.float64)
    if ym.ndim != 2 or ym.shape[1] != xg.size:
        raise ValueError(
            f"y_per_doc must have shape (n_docs, {xg.size}), got {ym.shape}"
        )
    n_docs, k = ym.shape
    if n_docs < 1 or k < 2:
        return {
            "slope": None,
            "intercept": None,
            "ci_low": None,
            "ci_high": None,
            "n_docs": int(n_docs),
            "n_points": int(k),
            "n_resamples": int(n_resamples),
            "resampling_unit": "document",
            "defined": False,
        }

    xc = xg - xg.mean()
    sxx = float(np.dot(xc, xc))
    if sxx <= 1e-15:
        return {
            "slope": None,
            "intercept": None,
            "ci_low": None,
            "ci_high": None,
            "n_docs": int(n_docs),
            "n_points": int(k),
            "n_resamples": int(n_resamples),
            "resampling_unit": "document",
            "defined": False,
        }

    weights = xc / sxx
    # Per-document slopes are linear in y, so mean of doc slopes == slope of doc mean
    doc_slopes = ym @ weights  # (n_docs,)
    y_mean = np.nanmean(ym, axis=0)
    slope_est = float(np.dot(y_mean - y_mean.mean(), weights))
    intercept_est = float(y_mean.mean() - slope_est * xg.mean())

    boot = document_bootstrap_ci(
        doc_slopes,
        stat_fn=lambda arr: float(np.nanmean(arr)),
        n_resamples=n_resamples,
        alpha=alpha,
        seed=seed,
    )
    return {
        "slope": slope_est,
        "intercept": intercept_est,
        "ci_low": boot["ci_low"],
        "ci_high": boot["ci_high"],
        "n_docs": int(n_docs),
        "n_points": int(k),
        "n_resamples": int(n_resamples),
        "resampling_unit": "document",
        "defined": bool(boot["defined"]),
    }


def censored_median(
    values: Sequence[float | None],
    flags: Sequence[str],
) -> dict[str, Any]:
    """Compute censored-aware median per H2 rules (never imputes censored values).

    Each item has flag in ``{"ok", "censored_low", "censored_high"}``.
    Censored-low items are placed at ``-inf``, censored-high at ``+inf``.
    Returns ``defined=False`` and ``median=None`` whenever >= 50% of items are
    censored on one side (or when the median straddles an infinite endpoint).
    """
    if len(values) != len(flags):
        raise ValueError(f"values and flags length mismatch: {len(values)} vs {len(flags)}")
    n_total = len(flags)
    if n_total == 0:
        return {
            "median": None,
            "iqr_uncensored": None,
            "q25_uncensored": None,
            "q75_uncensored": None,
            "defined": False,
            "reason": "empty",
            "n_total": 0,
            "n_ok": 0,
            "n_censored_low": 0,
            "n_censored_high": 0,
            "frac_censored_low": 0.0,
            "frac_censored_high": 0.0,
            "frac_censored_total": 0.0,
        }

    extended: list[float] = []
    uncensored: list[float] = []
    n_low = 0
    n_high = 0
    for val, flg in zip(values, flags):
        if flg == "censored_low":
            n_low += 1
            extended.append(float("-inf"))
        elif flg == "censored_high":
            n_high += 1
            extended.append(float("inf"))
        elif flg == "ok":
            if val is None or not math.isfinite(float(val)):
                raise ValueError(f"Flag 'ok' paired with non-finite value: {val}")
            fv = float(val)
            extended.append(fv)
            uncensored.append(fv)
        else:
            raise ValueError(f"Unknown censoring flag: '{flg}'")

    n_ok = len(uncensored)
    frac_low = float(n_low / n_total)
    frac_high = float(n_high / n_total)
    frac_tot = float((n_low + n_high) / n_total)

    if uncensored:
        u_arr = np.asarray(uncensored, dtype=np.float64)
        q25 = float(np.percentile(u_arr, 25))
        q75 = float(np.percentile(u_arr, 75))
        iqr = float(q75 - q25)
    else:
        q25 = None
        q75 = None
        iqr = None

    if frac_low >= 0.5 or frac_high >= 0.5:
        return {
            "median": None,
            "iqr_uncensored": iqr,
            "q25_uncensored": q25,
            "q75_uncensored": q75,
            "defined": False,
            "reason": "half_or_more_censored_on_one_side",
            "n_total": n_total,
            "n_ok": n_ok,
            "n_censored_low": n_low,
            "n_censored_high": n_high,
            "frac_censored_low": frac_low,
            "frac_censored_high": frac_high,
            "frac_censored_total": frac_tot,
        }

    ext_sorted = sorted(extended)
    mid = n_total // 2
    if n_total % 2 == 1:
        med = ext_sorted[mid]
    else:
        a, b = ext_sorted[mid - 1], ext_sorted[mid]
        med = 0.5 * (a + b) if (math.isfinite(a) and math.isfinite(b)) else float("nan")

    defined = math.isfinite(med)
    return {
        "median": float(med) if defined else None,
        "iqr_uncensored": iqr,
        "q25_uncensored": q25,
        "q75_uncensored": q75,
        "defined": defined,
        "reason": "ok" if defined else "median_straddles_censored_endpoint",
        "n_total": n_total,
        "n_ok": n_ok,
        "n_censored_low": n_low,
        "n_censored_high": n_high,
        "frac_censored_low": frac_low,
        "frac_censored_high": frac_high,
        "frac_censored_total": frac_tot,
    }


def exact_sign_test(lags: Sequence[float] | np.ndarray) -> dict[str, Any]:
    """Exact two-sided binomial sign test over non-tied lags (ties reported separately)."""
    arr = np.asarray(lags, dtype=np.float64)
    if arr.size == 0:
        return {
            "n_total": 0,
            "n_positive": 0,
            "n_negative": 0,
            "n_tied": 0,
            "frac_positive_non_tied": None,
            "p_value": 1.0,
        }
    n_pos = int(np.sum(arr > 0.0))
    n_neg = int(np.sum(arr < 0.0))
    n_tied = int(np.sum(arr == 0.0))
    n_non_tied = n_pos + n_neg
    if n_non_tied == 0:
        p_val = 1.0
        frac_pos = None
    else:
        p_val = float(scipy_stats.binomtest(n_pos, n_non_tied, 0.5, alternative="two-sided").pvalue)
        frac_pos = float(n_pos / n_non_tied)
    return {
        "n_total": int(arr.size),
        "n_positive": n_pos,
        "n_negative": n_neg,
        "n_tied": n_tied,
        "frac_positive_non_tied": frac_pos,
        "p_value": p_val,
    }


def intervals_overlap(ci_a: tuple[float, float], ci_b: tuple[float, float]) -> bool:
    """Return True iff closed intervals [a_lo, a_hi] and [b_lo, b_hi] overlap."""
    return float(max(ci_a[0], ci_b[0])) <= float(min(ci_a[1], ci_b[1]))


def check_h1b_i6_same_change(
    i1_delta_boot: dict[str, Any],
    i6_delta_boot: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate pre-registered H1b/I6 'same change at matched loss' criterion (Audit v2 §2.7).

    I6 counts as producing the same change as I1 iff its last-layer effective rank
    change relative to c=1 has the same sign as I1's at the matched c AND the two
    95% document-bootstrap intervals overlap.
    """
    if not (i1_delta_boot.get("defined") and i6_delta_boot.get("defined")):
        return {"same_change": False, "same_sign": False, "overlap": False, "defined": False}
    est1 = float(i1_delta_boot["estimate"])
    est6 = float(i6_delta_boot["estimate"])
    same_sign = (est1 > 0.0 and est6 > 0.0) or (est1 < 0.0 and est6 < 0.0)
    overlap = intervals_overlap(
        (float(i1_delta_boot["ci_low"]), float(i1_delta_boot["ci_high"])),
        (float(i6_delta_boot["ci_low"]), float(i6_delta_boot["ci_high"])),
    )
    return {
        "same_change": bool(same_sign and overlap),
        "same_sign": bool(same_sign),
        "overlap": bool(overlap),
        "defined": True,
    }


@dataclass(frozen=True)
class HeadClassDisplayConfig:
    """Display-only head classification thresholds from NEON_BUILD_SPEC / CORE_SCOPE (analyze continuous values)."""

    sink_mass_threshold: float = 0.3
    sink_dominated_threshold: float = 0.9
    nop_value_ratio_threshold: float = 0.5
    positional_offset_share_threshold: float = 0.5


@dataclass(frozen=True)
class H2RuleConfig:
    """H2 decision parameters from CORE_SCOPE / NEON_BUILD_SPEC."""

    final_factor_of_c1: float = 2.0
    median_censor_limit: float = 0.5


@dataclass(frozen=True)
class H3RuleConfig:
    """H3 sink-ablation parameters from CORE_SCOPE / NEON_BUILD_SPEC."""

    slope_ci_low_min: float = 0.0
    b1_minus_b2_ci_low_min: float = 0.0
    weak_sink_threshold: float = 0.1


@dataclass(frozen=True)
class D4RuleConfig:
    """D4 mechanical-null concentration parameters from CORE_SCOPE / NEON_BUILD_SPEC."""

    excess_supported_ci_low_min: float = 0.0
    excess_falsified_ci_high_max: float = -0.15
    secondary_sink_topk: int = 5


@dataclass(frozen=True)
class D1RuleConfig:
    """D1 order-of-events & non-sink control parameters from CORE_SCOPE / G4."""

    v_thresh: float = 0.7
    s_thresh: float = 0.3
    falsifier_max_violator_frac: float = 0.25
    sign_test_alpha: float = 0.05
    non_sink_relative_share_limit: float = 0.5
    sensitivity_v_thresh: tuple[float, ...] = (0.6, 0.8)
    sensitivity_s_thresh: tuple[float, ...] = (0.2, 0.4)


@dataclass(frozen=True)
class DecisionRuleConfig:
    """Centralized v6 CORE_SCOPE rule configuration (supports ``--rules-config <path.json>``)."""

    head_display: HeadClassDisplayConfig = field(default_factory=HeadClassDisplayConfig)
    h2: H2RuleConfig = field(default_factory=H2RuleConfig)
    h3: H3RuleConfig = field(default_factory=H3RuleConfig)
    d1: D1RuleConfig = field(default_factory=D1RuleConfig)
    d4: D4RuleConfig = field(default_factory=D4RuleConfig)
    status: str = "v6_core_scope"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "DecisionRuleConfig":
        hd_raw = dict(data.get("head_display", {}))
        h2_raw = dict(data.get("h2", data.get("H2", {})))
        h3_raw = dict(data.get("h3", data.get("H3", {})))
        d1_raw = dict(data.get("d1", data.get("D1", {})))
        d4_raw = dict(data.get("d4", data.get("D4", {})))
        if "sensitivity_v_thresh" in d1_raw:
            d1_raw["sensitivity_v_thresh"] = tuple(float(v) for v in d1_raw["sensitivity_v_thresh"])
        if "sensitivity_s_thresh" in d1_raw:
            d1_raw["sensitivity_s_thresh"] = tuple(float(v) for v in d1_raw["sensitivity_s_thresh"])
        return cls(
            head_display=HeadClassDisplayConfig(**hd_raw),
            h2=H2RuleConfig(**h2_raw),
            h3=H3RuleConfig(**h3_raw),
            d1=D1RuleConfig(**d1_raw),
            d4=D4RuleConfig(**d4_raw),
            status=str(data.get("status", "v6_core_scope")),
        )


def load_decision_rules(path: str | Path | None = None) -> DecisionRuleConfig:
    """Load a ``DecisionRuleConfig`` from an optional JSON file, falling back to v6 defaults."""
    if path is None:
        return DecisionRuleConfig()
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise ValueError(f"Decision rules config must be a JSON object, got {type(raw).__name__}")
    return DecisionRuleConfig.from_dict(raw)


def evaluate_d1_lags(
    steps: Sequence[int],
    sink_traj: np.ndarray,
    rho_v_traj: np.ndarray,
    *,
    v_thresh: float = 0.7,
    s_thresh: float = 0.3,
    falsifier_max_violator_frac: float = 0.25,
    sign_test_alpha: float = 0.05,
    non_sink_relative_share_limit: float = 0.5,
) -> dict[str, Any]:
    """Evaluate D1 order-of-events lags (t_S - t_V), half-change lags, exact sign test, and G4 non-sink control.

    Per CORE_SCOPE §5 D1 (G4):
    - Sink heads: final sink_mass > s_thresh; non-sink heads: final sink_mass <= s_thresh.
    - 'Same drop' falsifier checks final checkpoint rho_V < v_thresh shares:
      ``non_sink_same_drop`` holds when ``frac_non_sink_final_v_drop >= non_sink_relative_share_limit * frac_sink_final_v_drop``.
    - D1 is falsified if ``frac_violators > falsifier_max_violator_frac`` OR ``non_sink_same_drop``.
    - D1 holds if not falsified and non-tied lags have > 50% positive with exact sign test p < sign_test_alpha.
    """
    sink_arr = np.asarray(sink_traj, dtype=np.float64)
    rho_v_arr = np.asarray(rho_v_traj, dtype=np.float64)
    if sink_arr.shape != rho_v_arr.shape or sink_arr.ndim != 2:
        raise ValueError(f"Trajectory shape mismatch: {sink_arr.shape} vs {rho_v_arr.shape}")
    n_steps, n_heads = sink_arr.shape
    if n_steps != len(steps) or n_steps == 0:
        raise ValueError(f"steps length {len(steps)} does not match trajectory rows {n_steps}")

    final_sink = sink_arr[-1]
    final_rho_v = rho_v_arr[-1]
    sink_heads = [h for h in range(n_heads) if float(final_sink[h]) > s_thresh]
    non_sink_heads = [h for h in range(n_heads) if float(final_sink[h]) <= s_thresh]

    lags: list[float] = []
    half_change_lags: list[float] = []
    n_falsifier_violators = 0
    n_multi_crossing = 0
    per_head_records: list[dict[str, Any]] = []

    for h in sink_heads:
        s_curve = sink_arr[:, h]
        v_curve = rho_v_arr[:, h]
        s_crossings = [idx for idx in range(n_steps) if float(s_curve[idx]) > s_thresh]
        v_crossings = [idx for idx in range(n_steps) if float(v_curve[idx]) < v_thresh]
        above = s_curve > s_thresh
        transitions = int(np.sum(above[1:] != above[:-1]))
        if transitions > 1:
            n_multi_crossing += 1

        t_s = int(steps[s_crossings[0]]) if s_crossings else None
        t_v = int(steps[v_crossings[0]]) if v_crossings else None
        if s_crossings and float(v_curve[s_crossings[0]]) >= v_thresh:
            n_falsifier_violators += 1

        lag = float(t_s - t_v) if (t_s is not None and t_v is not None) else None
        if lag is not None:
            lags.append(lag)

        s_mid = 0.5 * (float(s_curve[0]) + float(s_curve[-1]))
        v_mid = 0.5 * (float(v_curve[0]) + float(v_curve[-1]))
        s_half_idx = next((idx for idx in range(n_steps) if float(s_curve[idx]) >= s_mid), n_steps - 1)
        v_half_idx = next((idx for idx in range(n_steps) if float(v_curve[idx]) <= v_mid), n_steps - 1)
        hc_lag = float(steps[s_half_idx] - steps[v_half_idx])
        half_change_lags.append(hc_lag)

        per_head_records.append(
            {
                "head_flat": int(h),
                "t_V": t_v,
                "t_S": t_s,
                "lag": lag,
                "half_change_lag": hc_lag,
                "rho_V_at_t_S": float(v_curve[s_crossings[0]]) if s_crossings else None,
                "multi_crossing": bool(transitions > 1),
            }
        )

    sink_final_v_drops = sum(1 for h in sink_heads if float(final_rho_v[h]) < v_thresh)
    non_sink_final_v_drops = sum(1 for h in non_sink_heads if float(final_rho_v[h]) < v_thresh)
    frac_sink_final_v_drop = float(sink_final_v_drops / max(1, len(sink_heads))) if sink_heads else 0.0
    frac_non_sink_final_v_drop = float(non_sink_final_v_drops / max(1, len(non_sink_heads))) if non_sink_heads else 0.0
    non_sink_same_drop = bool(
        len(sink_heads) > 0
        and len(non_sink_heads) > 0
        and frac_non_sink_final_v_drop > 0.0
        and frac_non_sink_final_v_drop >= float(non_sink_relative_share_limit) * frac_sink_final_v_drop
    )
    frac_violators = float(n_falsifier_violators / max(1, len(sink_heads))) if sink_heads else 0.0

    st_lag = exact_sign_test(lags)
    st_hc = exact_sign_test(half_change_lags)
    d1_falsified = bool(
        (len(sink_heads) > 0 and frac_violators > float(falsifier_max_violator_frac))
        or non_sink_same_drop
    )
    d1_supported = bool(
        (not d1_falsified)
        and len(sink_heads) > 0
        and st_lag["frac_positive_non_tied"] is not None
        and float(st_lag["frac_positive_non_tied"]) > 0.5
        and float(st_lag["p_value"]) < float(sign_test_alpha)
    )
    return {
        "v_thresh": float(v_thresh),
        "s_thresh": float(s_thresh),
        "falsifier_max_violator_frac": float(falsifier_max_violator_frac),
        "sign_test_alpha": float(sign_test_alpha),
        "non_sink_relative_share_limit": float(non_sink_relative_share_limit),
        "n_sink_heads": len(sink_heads),
        "n_non_sink_heads": len(non_sink_heads),
        "n_multi_crossing_heads": int(n_multi_crossing),
        "n_falsifier_violators": int(n_falsifier_violators),
        "frac_violators": frac_violators,
        "frac_sink_final_v_drop": frac_sink_final_v_drop,
        "frac_non_sink_final_v_drop": frac_non_sink_final_v_drop,
        "non_sink_same_drop": non_sink_same_drop,
        "median_lag_steps": float(np.median(lags)) if lags else None,
        "median_half_change_lag_steps": float(np.median(half_change_lags)) if half_change_lags else None,
        "sign_test_lag": st_lag,
        "sign_test_half_change": st_hc,
        "d1_falsified": d1_falsified,
        "d1_supported": d1_supported,
        "per_head": per_head_records,
    }
