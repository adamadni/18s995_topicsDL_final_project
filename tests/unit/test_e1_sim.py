"""Unit tests for E1 discrete-layer sphere simulator and finite-size gamma validation (Audit #1 & v4 §3)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from sdpa_dynamics.metrics import (
    C_GRID_25,
    compute_finite_size_gamma_refs,
    exact_fixed_gap_c_half,
    fit_c_half_and_gamma,
    fixed_gap_entropy,
    interpolate_c_half,
    make_log_position_bins,
)
from sdpa_dynamics.theory_sim import (
    DiscreteSphereConfig,
    measure_discrete_sphere_gamma,
    run_discrete_sphere_sim,
)


@pytest.mark.parametrize("pos_i", (20, 100, 1500))
def test_exact_fixed_gap_root_find_matches_25pt_grid_within_3pct(pos_i: int) -> None:
    """Audit #1: validate c_half interpolation against closed-form fixed-gap root-find within 3% in ln(c)."""
    gap = 3.0
    exact_c = exact_fixed_gap_c_half(pos_i, gap=gap, level=0.5)
    # Check closed-form root actually gives h == 0.5 to 1e-10
    assert float(fixed_gap_entropy(pos_i, gap, exact_c)) == pytest.approx(0.5, abs=1e-10)

    h_grid = fixed_gap_entropy(pos_i, gap, C_GRID_25)
    interp_c, flag = interpolate_c_half(h_grid, c_grid=C_GRID_25, level=0.5)
    assert flag == "ok" and interp_c is not None
    ln_err = abs(math.log(interp_c) - math.log(exact_c))
    assert ln_err <= 0.03


def test_finite_size_gamma_refs_same_aggregation_and_separation() -> None:
    """Audit #1, Owner Call #2 & v6 §5: per-run finite-size refs default to 20 seeds and report mean/SD/SE."""
    import inspect

    sig = inspect.signature(compute_finite_size_gamma_refs)
    assert sig.parameters["n_seeds"].default == 20
    assert sig.parameters["n_samples"].default >= 512

    bins_2048 = make_log_position_bins(2048, start=16, n_bins=12)
    sampled_2048 = [np.arange(lo, hi, dtype=np.int64) for lo, hi in bins_2048]
    refs = compute_finite_size_gamma_refs(
        sampled_2048, c_grid=C_GRID_25, level=0.5, n_samples=256, n_seeds=4, base_seed=42
    )
    assert refs["defined"] is True
    fg = refs["fixed_gap_gamma"]
    gs = refs["gaussian_gamma_mean"]
    sd = refs["gaussian_gamma_sd"]
    se = refs["gaussian_gamma_se"]
    assert fg is not None and gs is not None and sd is not None and se is not None
    assert se == pytest.approx(sd / math.sqrt(len(refs["gaussian_gamma_per_seed"])), rel=1e-12)
    assert 0.65 < fg < 0.95
    assert 0.10 < gs < 0.40
    assert fg > gs + 0.3
    assert len(refs["gaussian_gamma_per_seed"]) == 4


def test_fit_c_half_and_gamma_undefined_below_3_points() -> None:
    """Audit v3 §5: A1 at pilot/smoke tiers (<3 truncation lengths) returns defined=False cleanly."""
    h_2 = np.array([fixed_gap_entropy(192, 3.0, C_GRID_25), fixed_gap_entropy(448, 3.0, C_GRID_25)])
    fit = fit_c_half_and_gamma(h_2, [192.0, 448.0], [5000, 5000], c_grid=C_GRID_25, level=0.5, min_rows=1000)
    assert fit["defined"] is False
    assert fit["gamma"] is None
    assert fit["reason"] == "fewer_than_3_points"


def test_e1_discrete_sphere_attraction_vs_noop_and_adaptive_gamma() -> None:
    """Verify E1 discrete-layer float64 simulator: attraction vs no-op first token & G11 C_GRID_25."""
    cfg_att = DiscreteSphereConfig(
        n_tokens=64, dim=16, n_layers=12, eta=1.0, beta=4.0,
        init_mode="uniform", first_token_value_mode="position", first_token_key_bias=4.0, seed=42,
    )
    cfg_nop = DiscreteSphereConfig(
        n_tokens=64, dim=16, n_layers=12, eta=1.0, beta=4.0,
        init_mode="uniform", first_token_value_mode="zero", first_token_key_bias=4.0, seed=42,
    )
    r_att = run_discrete_sphere_sim(cfg_att)
    r_nop = run_discrete_sphere_sim(cfg_nop)
    assert r_att["cosine_to_first_final"] > 0.8
    assert r_nop["cosine_to_first_final"] < 0.3
    assert r_nop["erank_non_bos_final"] > r_att["erank_non_bos_final"]

    # Adaptive c-grid uses shifted 25-point C_GRID_25 and avoids censoring
    g_unif_incl = measure_discrete_sphere_gamma(
        n_tokens=256, dim=64, init_mode="uniform", seeds=(42, 43), max_rows_per_bin=16, exclude_self_diag=False
    )
    g_unif_past = measure_discrete_sphere_gamma(
        n_tokens=256, dim=64, init_mode="uniform", seeds=(42, 43), max_rows_per_bin=16, exclude_self_diag=True
    )
    g_plant = measure_discrete_sphere_gamma(
        n_tokens=256, dim=64, init_mode="planted", seeds=(42, 43), max_rows_per_bin=16, exclude_self_diag=False
    )
    for g in (g_unif_incl, g_unif_past, g_plant):
        assert g["fit"]["defined"] is True
        assert g["c_grid_len"] == len(C_GRID_25) == 25
        assert g["fit"]["n_censored_low"] == 0 and g["fit"]["n_censored_high"] == 0
    # Planted key (cosine 0.8) follows fixed-gap scaling; strictly-past uniform follows near-Gaussian scaling
    assert g_plant["fit"]["gamma"] > 0.65
    assert g_plant["fit"]["gamma"] > g_unif_past["fit"]["gamma"] + 0.25
    # In standard Q=K=x sphere self-attention, the self-key j==i has <x_i, x_i> = 1.0 (a built-in fixed gap)
    assert g_unif_incl["fit"]["gamma"] > 0.65


def test_g11_e1_sim_stays_in_float64_no_float32_downcast() -> None:
    """G11: run_discrete_sphere_sim must compute end-to-end in float64 without float32 truncation."""
    import torch

    orig_to = torch.Tensor.to
    saw_float32 = []

    def _spy_to(self, *args, **kwargs):
        dtype = kwargs.get("dtype")
        if dtype is None and args and isinstance(args[0], torch.dtype):
            dtype = args[0]
        if dtype == torch.float32:
            saw_float32.append(tuple(self.shape))
        return orig_to(self, *args, **kwargs)

    try:
        torch.Tensor.to = _spy_to  # type: ignore[method-assign]
        res = run_discrete_sphere_sim(DiscreteSphereConfig(n_tokens=32, dim=16, n_layers=3, seed=42), compute_c_curve=True)
        assert res["layer0_c_curve"] is not None
        assert saw_float32 == []
    finally:
        torch.Tensor.to = orig_to  # type: ignore[method-assign]

