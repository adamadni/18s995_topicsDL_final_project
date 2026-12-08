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
class S1RuleConfig:
    """Configurable S1 parameters (sink/head classification thresholds; pending final freeze)."""

    sink_mass_threshold: float = 0.3
    sink_dominated_threshold: float = 0.9
    nop_value_ratio_threshold: float = 0.7
    positional_offset_share_threshold: float = 0.5


@dataclass(frozen=True)
class S2RuleConfig:
    """Configurable S2 parameters (secondary-sink & D4 mechanical-null thresholds; pending final freeze)."""

    d4_excess_supported_min: float = 0.0
    d4_excess_falsified_max: float = -0.15
    secondary_sink_topk: int = 5


@dataclass(frozen=True)
class S3RuleConfig:
    """Configurable S3 parameters (H3 / sink-vs-content route thresholds; pending final freeze)."""

    h3_slope_min: float = 0.0
    h3_b1_minus_b2_min: float = 0.0
    weak_sink_threshold: float = 0.1
    route_dominance_ratio: float = 0.5


@dataclass(frozen=True)
class H2BimodalityRuleConfig:
    """Configurable H2 convergence & bimodality parameters (pending final freeze)."""

    method: str = "sarle_bimodality_coeff"
    sarle_bc_threshold: float = 5.0 / 9.0
    min_heads: int = 12
    min_mode_separation_ln_c: float = 1.0
    final_factor_of_c1: float = 2.0


@dataclass(frozen=True)
class D1RuleConfig:
    """Configurable D1 order-of-events decision parameters (pending final freeze)."""

    v_thresh: float = 0.7
    s_thresh: float = 0.3
    falsifier_max_violator_frac: float = 0.25
    sign_test_alpha: float = 0.05
    non_sink_max_v_drop_frac: float = 0.5
    sensitivity_v_thresh: tuple[float, ...] = (0.6, 0.8)
    sensitivity_s_thresh: tuple[float, ...] = (0.2, 0.4)


@dataclass(frozen=True)
class DecisionRuleConfig:
    """Centralized configurable decision rules for S1, S2, S3, H2-bimodality, and D1.

    All thresholds can be overridden via ``--rules-config <path.json>`` without code edits.
    """

    s1: S1RuleConfig = field(default_factory=S1RuleConfig)
    s2: S2RuleConfig = field(default_factory=S2RuleConfig)
    s3: S3RuleConfig = field(default_factory=S3RuleConfig)
    h2_bimodality: H2BimodalityRuleConfig = field(default_factory=H2BimodalityRuleConfig)
    d1: D1RuleConfig = field(default_factory=D1RuleConfig)
    status: str = "configurable_pending_freeze"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "DecisionRuleConfig":
        s1_raw = dict(data.get("s1", data.get("S1", {})))
        s2_raw = dict(data.get("s2", data.get("S2", {})))
        s3_raw = dict(data.get("s3", data.get("S3", {})))
        h2_raw = dict(data.get("h2_bimodality", data.get("H2_bimodality", {})))
        d1_raw = dict(data.get("d1", data.get("D1", {})))
        if "sensitivity_v_thresh" in d1_raw:
            d1_raw["sensitivity_v_thresh"] = tuple(float(v) for v in d1_raw["sensitivity_v_thresh"])
        if "sensitivity_s_thresh" in d1_raw:
            d1_raw["sensitivity_s_thresh"] = tuple(float(v) for v in d1_raw["sensitivity_s_thresh"])
        return cls(
            s1=S1RuleConfig(**s1_raw),
            s2=S2RuleConfig(**s2_raw),
            s3=S3RuleConfig(**s3_raw),
            h2_bimodality=H2BimodalityRuleConfig(**h2_raw),
            d1=D1RuleConfig(**d1_raw),
            status=str(data.get("status", "configurable_pending_freeze")),
        )


def load_decision_rules(path: str | Path | None = None) -> DecisionRuleConfig:
    """Load a ``DecisionRuleConfig`` from an optional JSON file, falling back to defaults."""
    if path is None:
        return DecisionRuleConfig()
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise ValueError(f"Decision rules config must be a JSON object, got {type(raw).__name__}")
    return DecisionRuleConfig.from_dict(raw)


def check_h2_bimodality(
    ln_c_half_values: Sequence[float] | np.ndarray,
    cfg: H2BimodalityRuleConfig | None = None,
) -> dict[str, Any]:
    """Configurable H2 bimodality diagnostic over uncensored head ``ln(c_half)`` values.

    Uses Sarle's bimodality coefficient ``BC = (skew^2 + 1) / (excess_kurtosis + 3 * (n-1)^2 / ((n-2)*(n-3)))``
    plus a 1D 2-means split separation check when ``method == 'sarle_bimodality_coeff'``.
    Returns ``is_bimodal`` and optional lower/upper group medians; all thresholds come from ``cfg``.
    """
    rule = cfg if cfg is not None else H2BimodalityRuleConfig()
    vals = np.asarray(ln_c_half_values, dtype=np.float64)
    vals = vals[np.isfinite(vals)]
    n = int(vals.size)
    if rule.method == "disabled" or n < max(4, int(rule.min_heads)):
        return {
            "defined": False,
            "method": rule.method,
            "n_heads": n,
            "sarle_bc": None,
            "mode_separation_ln_c": None,
            "is_bimodal": False,
            "group_low_median": None,
            "group_high_median": None,
            "rule_config": asdict(rule),
        }

    std = float(np.std(vals, ddof=0))
    if std <= 1e-12:
        return {
            "defined": True,
            "method": rule.method,
            "n_heads": n,
            "sarle_bc": 0.0,
            "mode_separation_ln_c": 0.0,
            "is_bimodal": False,
            "group_low_median": float(np.median(vals)),
            "group_high_median": float(np.median(vals)),
            "rule_config": asdict(rule),
        }

    skew = float(scipy_stats.skew(vals, bias=False))
    ex_kurt = float(scipy_stats.kurtosis(vals, fisher=True, bias=False))
    denom = ex_kurt + 3.0 * ((n - 1) ** 2) / ((n - 2) * (n - 3))
    bc = float((skew * skew + 1.0) / denom) if denom > 1e-12 else 0.0

    # Deterministic 1D 2-means split to quantify mode separation and group medians
    c_lo, c_hi = float(np.percentile(vals, 25)), float(np.percentile(vals, 75))
    for _ in range(25):
        mid = 0.5 * (c_lo + c_hi)
        low_g = vals[vals <= mid]
        high_g = vals[vals > mid]
        if low_g.size == 0 or high_g.size == 0:
            break
        new_lo, new_hi = float(low_g.mean()), float(high_g.mean())
        if abs(new_lo - c_lo) < 1e-9 and abs(new_hi - c_hi) < 1e-9:
            break
        c_lo, c_hi = new_lo, new_hi

    mid = 0.5 * (c_lo + c_hi)
    low_g = vals[vals <= mid]
    high_g = vals[vals > mid]
    sep = float(abs(c_hi - c_lo))
    is_bimodal = bool(
        bc > float(rule.sarle_bc_threshold)
        and sep >= float(rule.min_mode_separation_ln_c)
        and low_g.size >= 2
        and high_g.size >= 2
    )
    return {
        "defined": True,
        "method": rule.method,
        "n_heads": n,
        "sarle_bc": bc,
        "mode_separation_ln_c": sep,
        "is_bimodal": is_bimodal,
        "group_low_n": int(low_g.size),
        "group_high_n": int(high_g.size),
        "group_low_median": float(np.median(low_g)) if low_g.size else None,
        "group_high_median": float(np.median(high_g)) if high_g.size else None,
        "rule_config": asdict(rule),
    }
