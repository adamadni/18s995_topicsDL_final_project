"""Unit tests for sdpa_dynamics.theory_sim (Feature F6)."""

from __future__ import annotations

import json
import math

import pytest

from sdpa_dynamics.theory_sim import (
    VALID_NORM_MODES,
    VALID_VALUE_MODES,
    SimConfig,
    run_sdpa_dynamics,
)

REQUIRED_STEP_KEYS = {
    "step",
    "t",
    "cosine_non_bos_mean",
    "cosine_to_bos_mean",
    "erank_all",
    "erank_non_bos",
    "attn_entropy_mean",
    "attn_entropy_non_bos",
    "attn_ipr_mean",
    "sink1_mean",
    "token0_drift",
}


def test_causal_identity_token0_anchor_and_collapse() -> None:
    cfg = SimConfig(
        n_tokens=24,
        dim=8,
        steps=60,
        dt=0.25,
        beta=2.0,
        causal=True,
        value_mode="identity",
        norm_mode="sphere",
        seed=42,
    )
    res = run_sdpa_dynamics(cfg)
    assert len(res["trajectory"]) == cfg.steps + 1
    assert REQUIRED_STEP_KEYS.issubset(res["final"].keys())
    assert res["final"]["token0_drift"] == 0.0
    assert res["final"]["cosine_to_bos_mean"] > 0.95
    assert res["final"]["cosine_non_bos_mean"] > 0.95
    assert res["final"]["erank_non_bos"] < res["trajectory"][0]["erank_non_bos"]
    json.dumps(res)


def test_bidirectional_moves_token0() -> None:
    cfg = SimConfig(
        n_tokens=24,
        dim=8,
        steps=60,
        dt=0.25,
        beta=2.0,
        causal=False,
        value_mode="identity",
        norm_mode="sphere",
        seed=42,
    )
    res = run_sdpa_dynamics(cfg)
    assert res["final"]["token0_drift"] > 0.05
    assert res["final"]["cosine_non_bos_mean"] > 0.95


def test_key_clustering_increases_attention_entropy() -> None:
    cfg = SimConfig(
        n_tokens=24,
        dim=8,
        steps=60,
        dt=0.25,
        beta=4.0,
        causal=True,
        value_mode="identity",
        norm_mode="sphere",
        seed=7,
    )
    res = run_sdpa_dynamics(cfg)
    assert res["final"]["cosine_non_bos_mean"] > res["trajectory"][0]["cosine_non_bos_mean"]
    assert res["final"]["attn_entropy_mean"] > res["trajectory"][0]["attn_entropy_mean"]


def test_nop_sink_suppresses_bos_attraction() -> None:
    base_kwargs = dict(
        n_tokens=24,
        dim=8,
        steps=50,
        dt=0.25,
        beta=2.0,
        causal=True,
        value_mode="identity",
        norm_mode="sphere",
        seed=42,
    )
    res_attract = run_sdpa_dynamics(SimConfig(**base_kwargs, nop_sink_zero_v0=False))
    res_nop = run_sdpa_dynamics(SimConfig(**base_kwargs, nop_sink_zero_v0=True))

    assert res_nop["final"]["token0_drift"] == 0.0
    assert res_nop["final"]["cosine_to_bos_mean"] < res_attract["final"]["cosine_to_bos_mean"] - 0.1


def test_beta_controls_initial_entropy_and_ipr() -> None:
    res_low = run_sdpa_dynamics(SimConfig(n_tokens=24, dim=8, steps=1, beta=0.2, seed=42))
    res_high = run_sdpa_dynamics(SimConfig(n_tokens=24, dim=8, steps=1, beta=8.0, seed=42))
    assert res_high["trajectory"][0]["attn_entropy_mean"] < res_low["trajectory"][0]["attn_entropy_mean"]
    assert res_high["trajectory"][0]["attn_ipr_mean"] > res_low["trajectory"][0]["attn_ipr_mean"]


def test_pre_ln_clusters_slower_than_sphere_and_symmetric_neg_repels() -> None:
    res_sphere = run_sdpa_dynamics(
        SimConfig(n_tokens=20, dim=8, steps=20, dt=0.25, beta=2.0, norm_mode="sphere", seed=11)
    )
    res_preln = run_sdpa_dynamics(
        SimConfig(n_tokens=20, dim=8, steps=20, dt=0.25, beta=2.0, norm_mode="pre_ln", seed=11)
    )
    assert res_preln["final"]["cosine_non_bos_mean"] < res_sphere["final"]["cosine_non_bos_mean"]

    res_neg = run_sdpa_dynamics(
        SimConfig(
            n_tokens=20,
            dim=8,
            steps=40,
            dt=0.25,
            beta=2.0,
            value_mode="symmetric_neg",
            norm_mode="sphere",
            seed=11,
        )
    )
    assert res_neg["final"]["cosine_non_bos_mean"] < 0.3


@pytest.mark.parametrize("value_mode", VALID_VALUE_MODES)
@pytest.mark.parametrize("norm_mode", VALID_NORM_MODES)
def test_all_value_and_norm_modes_finite(value_mode: str, norm_mode: str) -> None:
    cfg = SimConfig(
        n_tokens=12,
        dim=6,
        steps=10,
        dt=0.2,
        beta=1.5,
        causal=True,
        value_mode=value_mode,
        norm_mode=norm_mode,
        seed=99,
    )
    res = run_sdpa_dynamics(cfg)
    assert len(res["trajectory"]) == 11
    for entry in res["trajectory"]:
        assert REQUIRED_STEP_KEYS.issubset(entry.keys())
        for k, v in entry.items():
            if isinstance(v, float):
                assert math.isfinite(v), f"{value_mode}/{norm_mode} non-finite {k}={v}"


def test_determinism_and_invalid_config() -> None:
    cfg = SimConfig(n_tokens=12, dim=6, steps=10, seed=123)
    r1 = run_sdpa_dynamics(cfg)
    r2 = run_sdpa_dynamics(cfg)
    assert r1["final"] == r2["final"]

    with pytest.raises(ValueError):
        SimConfig(value_mode="not_a_mode")
    with pytest.raises(ValueError):
        SimConfig(norm_mode="not_a_norm")
    with pytest.raises(ValueError):
        SimConfig(dt=-0.1)
