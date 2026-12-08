"""Unit tests for sdpa_dynamics.metrics (Features F2-F5)."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest
import torch

from sdpa_dynamics.metrics import (
    compute_attention_metrics,
    compute_residual_geometry,
    compute_value_spectral_alignment,
    compute_value_transport_metrics,
)

ATTN_KEYS_NO_LOGITS = {
    "sink1_mean",
    "sink1_frac_heads",
    "general_sink_herfindahl",
    "general_sink_top1_non_bos",
    "general_sink_top3_mass",
    "secondary_sink_max_non_bos",
    "attn_entropy_mean",
    "attn_entropy_non_bos",
    "attn_ipr_mean",
}
ATTN_KEYS_WITH_LOGITS = ATTN_KEYS_NO_LOGITS | {"logit_spread_allrows", "logit_gap_allrows"}
VALUE_KEYS = {"rho_v_sink", "sink_update_ratio", "frac_nop_heads", "frac_broadcast_heads"}
RESID_KEYS = {
    "erank_all",
    "erank_non_bos",
    "cosine_non_bos_mean",
    "cosine_to_bos_mean",
    "bos_norm_ratio",
    "channel_kurtosis_all",
    "channel_kurtosis_non_bos",
    "anisotropy_top1_sv_ratio_all",
    "anisotropy_top1_sv_ratio_non_bos",
}
SPEC_KEYS = {"v_lambda_max_real", "v_spectral_gap", "non_bos_eigenvector_alignment"}


def _assert_finite_json_floats(d: dict[str, float], expected_keys: set[str]) -> None:
    assert set(d.keys()) == expected_keys
    for k, v in d.items():
        assert isinstance(v, float), f"{k} is {type(v)}, expected float"
        assert math.isfinite(v), f"{k} is non-finite: {v}"
    json.dumps(d)


def test_attention_metrics_pure_bos_sink() -> None:
    t = 8
    attn = torch.zeros((1, 2, t, t), dtype=torch.float32)
    attn[:, :, :, 0] = 1.0
    m = compute_attention_metrics(attn)
    _assert_finite_json_floats(m, ATTN_KEYS_NO_LOGITS)
    assert m["sink1_mean"] == pytest.approx(1.0, abs=1e-12)
    assert m["sink1_frac_heads"] == pytest.approx(1.0, abs=1e-12)
    assert m["attn_entropy_mean"] == pytest.approx(0.0, abs=1e-12)
    assert m["attn_entropy_non_bos"] == pytest.approx(0.0, abs=1e-12)
    assert m["attn_ipr_mean"] == pytest.approx(1.0, abs=1e-12)
    assert m["general_sink_herfindahl"] == pytest.approx(1.0, abs=1e-10)
    assert m["general_sink_top1_non_bos"] == pytest.approx(0.0, abs=1e-12)
    assert m["secondary_sink_max_non_bos"] == pytest.approx(0.0, abs=1e-12)


def test_attention_metrics_uniform_causal() -> None:
    t = 10
    attn = torch.zeros((1, 1, t, t), dtype=torch.float64)
    for i in range(t):
        attn[0, 0, i, : i + 1] = 1.0 / (i + 1)
    m = compute_attention_metrics(attn)
    _assert_finite_json_floats(m, ATTN_KEYS_NO_LOGITS)

    expected_sink1 = sum(1.0 / (i + 1) for i in range(t)) / t
    expected_ent = sum(math.log(i + 1) for i in range(t)) / t
    expected_ipr = sum(1.0 / (i + 1) for i in range(t)) / t

    assert m["sink1_mean"] == pytest.approx(expected_sink1, abs=1e-10)
    assert m["attn_entropy_mean"] == pytest.approx(expected_ent, abs=1e-10)
    assert m["attn_ipr_mean"] == pytest.approx(expected_ipr, abs=1e-10)


def test_attention_metrics_secondary_sink_and_identity_guard() -> None:
    t = 8
    # Secondary sink at j=2: all future queries i > 2 put 0.8 on token 2
    attn = torch.zeros((1, 1, t, t), dtype=torch.float64)
    for i in range(t):
        if i <= 2:
            attn[0, 0, i, i] = 1.0
        else:
            attn[0, 0, i, 2] = 0.8
            attn[0, 0, i, i] = 0.2
    m = compute_attention_metrics(attn)
    assert m["secondary_sink_max_non_bos"] == pytest.approx(0.8, abs=1e-10)

    # Pure identity/diagonal head: A_{i,i} = 1 -> must NOT falsely register as secondary sink
    eye_attn = torch.eye(t, dtype=torch.float64).unsqueeze(0).unsqueeze(0)
    m_eye = compute_attention_metrics(eye_attn)
    assert m_eye["secondary_sink_max_non_bos"] == pytest.approx(0.0, abs=1e-12)


def test_attention_metrics_logits_content_spread_and_bfloat16() -> None:
    t = 6
    gen = torch.Generator().manual_seed(0)
    raw = torch.randn((1, 2, t, t), generator=gen, dtype=torch.float32)
    mask = torch.triu(torch.ones((t, t), dtype=torch.bool), diagonal=1)
    logits = raw.masked_fill(mask, float("-inf"))
    attn = torch.softmax(logits, dim=-1)

    m1 = compute_attention_metrics(attn, logits=raw)
    _assert_finite_json_floats(m1, ATTN_KEYS_WITH_LOGITS)
    assert "beta_eff_std" not in m1

    m3 = compute_attention_metrics(torch.softmax(3.0 * logits, dim=-1), logits=3.0 * raw)
    assert m3["logit_spread_allrows"] == pytest.approx(3.0 * m1["logit_spread_allrows"], rel=1e-5)
    assert m3["logit_gap_allrows"] == pytest.approx(3.0 * m1["logit_gap_allrows"], rel=1e-5)

    # bfloat16 with finfo.min masking sentinel (only unmasked content keys j=1..i are read)
    logits_bf16 = raw.to(torch.bfloat16).masked_fill(mask, torch.finfo(torch.bfloat16).min)
    m_bf = compute_attention_metrics(attn.to(torch.bfloat16), logits=logits_bf16)
    _assert_finite_json_floats(m_bf, ATTN_KEYS_WITH_LOGITS)
    assert m_bf["logit_spread_allrows"] == pytest.approx(m1["logit_spread_allrows"], rel=2e-2)


def test_value_transport_nop_vs_broadcast() -> None:
    t, dv = 6, 8
    attn = torch.zeros((1, 2, t, t), dtype=torch.float64)
    for i in range(t):
        if i == 0:
            attn[:, :, 0, 0] = 1.0
        else:
            attn[:, :, i, 0] = 0.8
            attn[:, :, i, i] = 0.2

    values = torch.zeros((1, 2, t, dv), dtype=torch.float64)
    values[:, :, 1:, 0] = 1.0  # unit norm for non-sink tokens
    # Head 0: NOP (||v_0|| = 0.01)
    values[0, 0, 0, 0] = 0.01
    # Head 1: Broadcast (||v_0|| = 2.0)
    values[0, 1, 0, 0] = 2.0

    m_nop = compute_value_transport_metrics(attn[:, 0:1], values[:, 0:1], sink_idx=0)
    _assert_finite_json_floats(m_nop, VALUE_KEYS)
    assert m_nop["rho_v_sink"] == pytest.approx(0.01, rel=1e-5)
    assert m_nop["frac_nop_heads"] == pytest.approx(1.0)
    assert m_nop["frac_broadcast_heads"] == pytest.approx(0.0)
    assert m_nop["sink_update_ratio"] < 0.1

    m_bc = compute_value_transport_metrics(attn[:, 1:2], values[:, 1:2], sink_idx=0)
    assert m_bc["rho_v_sink"] == pytest.approx(2.0, rel=1e-5)
    assert m_bc["frac_nop_heads"] == pytest.approx(0.0)
    assert m_bc["frac_broadcast_heads"] == pytest.approx(1.0)
    assert m_bc["sink_update_ratio"] > 5.0

    m_mix = compute_value_transport_metrics(attn, values, sink_idx=0)
    assert m_mix["frac_nop_heads"] == pytest.approx(0.5)
    assert m_mix["frac_broadcast_heads"] == pytest.approx(0.5)


def test_residual_geometry_bos_outlier_decoupling() -> None:
    # Theorem 1 decoupling: BOS norm 1000 + 16 mutually orthogonal unit non-BOS tokens in R^32
    d = 32
    t = 17
    h = torch.zeros((1, t, d), dtype=torch.float64)
    h[0, 0, 0] = 1000.0
    for j in range(1, t):
        h[0, j, j] = 1.0

    m = compute_residual_geometry(h, bos_idx=0)
    _assert_finite_json_floats(m, RESID_KEYS)
    assert m["erank_all"] < 1.5
    assert m["erank_non_bos"] == pytest.approx(16.0, rel=1e-5)
    assert abs(m["cosine_non_bos_mean"]) < 1e-10
    assert abs(m["cosine_to_bos_mean"]) < 1e-10
    assert m["bos_norm_ratio"] == pytest.approx(1000.0, rel=1e-5)
    assert m["anisotropy_top1_sv_ratio_all"] > 0.99
    assert m["anisotropy_top1_sv_ratio_non_bos"] == pytest.approx(1.0 / 16.0, rel=1e-5)


def test_residual_geometry_cluster_and_kurtosis() -> None:
    gen = torch.Generator().manual_seed(123)
    h_gauss = torch.randn((2, 16, 512), generator=gen, dtype=torch.float64)
    m_gauss = compute_residual_geometry(h_gauss)
    assert 2.5 < m_gauss["channel_kurtosis_all"] < 3.5

    h_spike = h_gauss.clone()
    h_spike[:, :, 0] = 100.0
    m_spike = compute_residual_geometry(h_spike)
    assert m_spike["channel_kurtosis_all"] > 50.0

    # Identical non-BOS vectors -> cosine_non_bos_mean == 1.0, erank_non_bos == 1.0
    h_col = torch.ones((1, 8, 16), dtype=torch.float64)
    m_col = compute_residual_geometry(h_col)
    assert m_col["cosine_non_bos_mean"] == pytest.approx(1.0, abs=1e-10)
    assert m_col["erank_non_bos"] == pytest.approx(1.0, abs=1e-10)


def test_value_spectral_alignment_symmetric_and_nonsymmetric() -> None:
    w_sym = torch.diag(torch.tensor([5.0, 2.0, 1.0, 0.5], dtype=torch.float64))
    h_align = torch.zeros((1, 5, 4), dtype=torch.float64)
    h_align[0, 0, 1] = 1.0
    h_align[0, 1:, 0] = torch.tensor([2.0, -3.0, 1.0, -0.5], dtype=torch.float64)
    m = compute_value_spectral_alignment(h_align, w_sym, bos_idx=0)
    _assert_finite_json_floats(m, SPEC_KEYS)
    assert m["v_lambda_max_real"] == pytest.approx(5.0, abs=1e-10)
    assert m["v_spectral_gap"] == pytest.approx(3.0, abs=1e-10)
    assert m["non_bos_eigenvector_alignment"] == pytest.approx(1.0, abs=1e-10)

    h_ortho = torch.zeros((1, 5, 4), dtype=torch.float64)
    h_ortho[0, :, 1] = 1.0
    m_o = compute_value_spectral_alignment(h_ortho, w_sym, bos_idx=0)
    assert m_o["non_bos_eigenvector_alignment"] == pytest.approx(0.0, abs=1e-10)

    # Non-symmetric rotation + scaling (complex eigenvalues)
    w_rot = torch.tensor(
        [[0.0, -2.0, 0.0], [2.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float64
    )
    h_rot = torch.randn((1, 4, 3), dtype=torch.float64)
    m_rot = compute_value_spectral_alignment(h_rot, w_rot)
    _assert_finite_json_floats(m_rot, SPEC_KEYS)
    assert 0.0 <= m_rot["non_bos_eigenvector_alignment"] <= 1.0


def test_metrics_edge_cases_and_numpy_inputs() -> None:
    # T=1, T=2, all-zero tensors, numpy arrays
    for t in (1, 2):
        a = np.eye(t, dtype=np.float32)[None, None, :, :]
        v = np.zeros((1, 1, t, 4), dtype=np.float32)
        h = np.zeros((1, t, 4), dtype=np.float32)
        w = np.eye(4, dtype=np.float32)

        _assert_finite_json_floats(compute_attention_metrics(a), ATTN_KEYS_NO_LOGITS)
        _assert_finite_json_floats(compute_value_transport_metrics(a, v), VALUE_KEYS)
        _assert_finite_json_floats(compute_residual_geometry(h), RESID_KEYS)
        _assert_finite_json_floats(compute_value_spectral_alignment(h, w), SPEC_KEYS)
