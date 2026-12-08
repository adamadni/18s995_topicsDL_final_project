"""Tier 2 E2E Tests: Boundary conditions, degeneracies, outlier decoupling, and error handling.

Derived strictly from PROJECT.md Interface Contracts 1-4 and ORIGINAL_REQUEST.md.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

_E2E_DIR = str(Path(__file__).resolve().parent)
if _E2E_DIR not in sys.path:
    sys.path.insert(0, _E2E_DIR)

import conftest as e2e


def _make_causal_uniform(B: int, H: int, T: int):
    import torch

    attn = torch.zeros(B, H, T, T, dtype=torch.float32)
    for i in range(T):
        attn[:, :, i, : i + 1] = 1.0 / (i + 1)
    return attn


def _make_causal_delta_bos(B: int, H: int, T: int):
    import torch

    attn = torch.zeros(B, H, T, T, dtype=torch.float32)
    attn[:, :, :, 0] = 1.0
    return attn


# ---------------------------------------------------------------------------
# 1. Short & Single-Token Sequences (T=1, T=2)
# ---------------------------------------------------------------------------


@pytest.mark.tier2
class TestShortSequences:
    def test_metrics_single_token_t1(self) -> None:
        import torch
        from sdpa_dynamics.metrics import (
            compute_attention_metrics,
            compute_residual_geometry,
            compute_value_spectral_alignment,
            compute_value_transport_metrics,
        )

        attn = torch.ones(1, 2, 1, 1)
        logits = torch.zeros(1, 2, 1, 1)
        values = torch.randn(1, 2, 1, 8)
        hidden = torch.randn(1, 1, 8)
        w_ov = torch.eye(8)

        m_attn = compute_attention_metrics(attn, logits=logits)
        m_val = compute_value_transport_metrics(attn, values, sink_idx=0)
        m_res = compute_residual_geometry(hidden, bos_idx=0)
        m_spec = compute_value_spectral_alignment(hidden, w_ov, bos_idx=0)

        for name, d in [
            ("attn_t1", m_attn),
            ("val_t1", m_val),
            ("res_t1", m_res),
            ("spec_t1", m_spec),
        ]:
            e2e.assert_finite_json_serializable(d, context=name)

        assert math.isclose(m_attn["sink1_mean"], 1.0, abs_tol=1e-6)
        assert abs(m_attn["attn_entropy_mean"]) < 1e-5
        assert math.isclose(m_attn["general_sink_herfindahl"], 1.0, abs_tol=1e-5)

    def test_metrics_two_tokens_t2(self) -> None:
        import torch
        from sdpa_dynamics.metrics import (
            compute_attention_metrics,
            compute_residual_geometry,
            compute_value_spectral_alignment,
            compute_value_transport_metrics,
        )

        torch.manual_seed(101)
        attn = _make_causal_uniform(1, 2, 2)
        logits = torch.tensor([[[[0.0, float("-inf")], [0.0, 0.0]]]]).expand(1, 2, 2, 2).clone()
        values = torch.randn(1, 2, 2, 8)
        hidden = torch.randn(1, 2, 8)
        w_ov = torch.randn(8, 8)

        for name, d in [
            ("attn_t2", compute_attention_metrics(attn, logits=logits)),
            ("val_t2", compute_value_transport_metrics(attn, values)),
            ("res_t2", compute_residual_geometry(hidden)),
            ("spec_t2", compute_value_spectral_alignment(hidden, w_ov)),
        ]:
            e2e.assert_finite_json_serializable(d, context=name)

    @pytest.mark.parametrize("seq_len", [1, 2])
    def test_model_and_sim_short_sequences(self, seq_len: int) -> None:
        import torch
        from sdpa_dynamics.models import TinyTransformerConfig
        from sdpa_dynamics.theory_sim import SimConfig, run_sdpa_dynamics

        torch.manual_seed(102)
        cfg = TinyTransformerConfig(
            vocab_size=32, max_seq_len=16, n_layers=2, d_model=16, n_heads=2, mlp_ratio=2
        )
        model = e2e.build_tiny_transformer(cfg)
        input_ids = torch.randint(0, 32, (1, seq_len))
        lm_logits, diag = e2e.unpack_forward_diagnostics(
            model(input_ids, return_diagnostics=True), n_layers=2
        )
        assert lm_logits.shape == (1, seq_len, 32)
        assert torch.isfinite(lm_logits).all()
        assert torch.isfinite(diag["attentions"][0]).all()

        if seq_len >= 2:
            res = run_sdpa_dynamics(SimConfig(n_tokens=seq_len, dim=4, steps=5, seed=7))
            e2e.assert_finite_json_serializable(res, context=f"sim_t{seq_len}")


# ---------------------------------------------------------------------------
# 2. Extreme Inverse Temperatures (beta -> 0 and beta -> inf)
# ---------------------------------------------------------------------------


@pytest.mark.tier2
class TestExtremeBetaStability:
    @pytest.mark.parametrize("beta", [0.0, 1e-6])
    def test_theory_sim_extreme_low_beta(self, beta: float) -> None:
        from sdpa_dynamics.theory_sim import SimConfig, run_sdpa_dynamics

        T = 8
        res = run_sdpa_dynamics(
            SimConfig(n_tokens=T, dim=8, steps=10, beta=beta, causal=True, seed=42)
        )
        e2e.assert_finite_json_serializable(res, context=f"sim_low_beta_{beta}")

        causal_uniform_entropy = sum(math.log(i + 1) for i in range(T)) / T
        assert res["final"]["attn_entropy_mean"] > 0.95 * causal_uniform_entropy

    @pytest.mark.parametrize("beta", [100.0, 1000.0])
    def test_theory_sim_extreme_high_beta(self, beta: float) -> None:
        from sdpa_dynamics.theory_sim import SimConfig, run_sdpa_dynamics

        res = run_sdpa_dynamics(
            SimConfig(n_tokens=8, dim=8, steps=10, beta=beta, causal=True, seed=42)
        )
        e2e.assert_finite_json_serializable(res, context=f"sim_high_beta_{beta}")
        # Step 0 has random spread tokens so high beta must sharpen attention cleanly
        assert res["trajectory"][0]["attn_entropy_mean"] < 0.5
        assert res["trajectory"][0]["attn_ipr_mean"] > 0.5

    @pytest.mark.parametrize("scale", [1e-6, 1e3])
    def test_attention_metrics_extreme_logits(self, scale: float) -> None:
        import torch
        from sdpa_dynamics.metrics import compute_attention_metrics

        torch.manual_seed(103)
        T = 8
        raw = torch.randn(1, 2, T, T) * scale
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
        masked = raw.masked_fill(mask, float("-inf"))
        attn = torch.softmax(masked, dim=-1)

        m = compute_attention_metrics(attn, logits=masked)
        e2e.assert_finite_json_serializable(m, context=f"extreme_logits_{scale}")

    @pytest.mark.parametrize("beta_scale", [0.0, 1e-6, 100.0])
    def test_tiny_transformer_extreme_beta_scale(self, beta_scale: float) -> None:
        import torch
        from sdpa_dynamics.models import TinyTransformerConfig

        torch.manual_seed(104)
        cfg = TinyTransformerConfig(
            vocab_size=32,
            max_seq_len=16,
            n_layers=2,
            d_model=16,
            n_heads=2,
            mlp_ratio=2,
            beta_scale=beta_scale,
        )
        model = e2e.build_tiny_transformer(cfg)
        input_ids = torch.randint(0, 32, (1, 8))
        lm_logits, diag = e2e.unpack_forward_diagnostics(
            model(input_ids, return_diagnostics=True), n_layers=2
        )
        assert torch.isfinite(lm_logits).all()
        for l_idx in range(2):
            assert torch.isfinite(diag["attentions"][l_idx]).all()
            assert torch.isfinite(diag["values"][l_idx]).all()
        for hs in diag["hidden_states"]:
            assert torch.isfinite(hs).all()


# ---------------------------------------------------------------------------
# 3. Massive BOS Norm Outlier Decoupling Invariant (10^4x)
# ---------------------------------------------------------------------------


@pytest.mark.tier2
class TestMassiveBOSOutlierDecoupling:
    def test_massive_bos_norm_decouples_non_bos_metrics(self) -> None:
        import torch
        from sdpa_dynamics.metrics import compute_residual_geometry

        T, d = 16, 16
        h_base = torch.eye(T, d, dtype=torch.float32).unsqueeze(0)
        h_huge = h_base.clone()
        h_huge[:, 0, :] *= 1e4

        m_base = compute_residual_geometry(h_base, bos_idx=0)
        m_huge = compute_residual_geometry(h_huge, bos_idx=0)

        e2e.assert_finite_json_serializable(m_base, context="bos_base")
        e2e.assert_finite_json_serializable(m_huge, context="bos_huge")

        # Non-BOS metrics must be invariant to 10^4x BOS outlier scaling
        for key in (
            "erank_non_bos",
            "cosine_non_bos_mean",
            "anisotropy_top1_sv_ratio_non_bos",
            "channel_kurtosis_non_bos",
        ):
            assert math.isclose(m_base[key], m_huge[key], rel_tol=1e-4, abs_tol=1e-4), (
                f"Non-BOS metric {key} was contaminated by BOS outlier: "
                f"base={m_base[key]}, huge={m_huge[key]}"
            )

        # Raw/BOS-sensitive metrics must reflect the massive outlier
        assert m_huge["bos_norm_ratio"] > 5e3
        assert m_huge["erank_all"] < 1.1
        assert m_huge["erank_non_bos"] > 5.0
        assert m_huge["anisotropy_top1_sv_ratio_all"] > 0.99

    def test_massive_bos_norm_custom_bos_idx(self) -> None:
        import torch
        from sdpa_dynamics.metrics import compute_residual_geometry

        T, d = 16, 16
        h = torch.eye(T, d, dtype=torch.float32).unsqueeze(0)
        h[:, 3, :] *= 1e4

        m = compute_residual_geometry(h, bos_idx=3)
        e2e.assert_finite_json_serializable(m, context="bos_idx3")
        assert m["bos_norm_ratio"] > 5e3
        assert m["erank_non_bos"] > 5.0


# ---------------------------------------------------------------------------
# 4. Zero Value Vector v_0 = 0 (Pure NOP Sink) & All-Zero Degeneracies
# ---------------------------------------------------------------------------


@pytest.mark.tier2
class TestZeroValueDegeneracies:
    def test_zero_v0_pure_nop_sink(self) -> None:
        import torch
        from sdpa_dynamics.metrics import compute_value_transport_metrics

        torch.manual_seed(105)
        B, H, T, d_v = 1, 4, 8, 8
        attn = torch.zeros(B, H, T, T)
        attn[:, :, 0, 0] = 1.0
        for i in range(1, T):
            attn[:, :, i, 0] = 0.95
            attn[:, :, i, 1 : i + 1] = 0.05 / i

        v = torch.randn(B, H, T, d_v)
        v = v / v.norm(dim=-1, keepdim=True)
        v[:, :, 0, :] = 0.0

        m = compute_value_transport_metrics(attn, v, sink_idx=0)
        e2e.assert_finite_json_serializable(m, context="pure_nop_v0")
        assert abs(m["rho_v_sink"]) < 1e-6
        assert abs(m["sink_update_ratio"]) < 1e-6
        assert math.isclose(m["frac_nop_heads"], 1.0, abs_tol=1e-6)
        assert math.isclose(m["frac_broadcast_heads"], 0.0, abs_tol=1e-6)

    def test_all_zero_values_no_nan(self) -> None:
        import torch
        from sdpa_dynamics.metrics import compute_value_transport_metrics

        attn = _make_causal_uniform(1, 2, 6)
        v = torch.zeros(1, 2, 6, 8)
        m = compute_value_transport_metrics(attn, v, sink_idx=0)
        e2e.assert_finite_json_serializable(m, context="all_zero_values")

    def test_theory_sim_nop_sink_zero_v0_stability(self) -> None:
        from sdpa_dynamics.theory_sim import SimConfig, run_sdpa_dynamics

        res = run_sdpa_dynamics(
            SimConfig(
                n_tokens=8, dim=8, steps=15, beta=5.0, causal=True, nop_sink_zero_v0=True, seed=42
            )
        )
        e2e.assert_finite_json_serializable(res, context="sim_nop_stability")
        assert res["final"]["token0_drift"] < 1e-5


# ---------------------------------------------------------------------------
# 5. Causal Uniform vs. Delta-Peaked Attention Analytical Identities
# ---------------------------------------------------------------------------


@pytest.mark.tier2
class TestAttentionExtremes:
    def test_causal_uniform_analytical_entropy_and_ipr(self) -> None:
        from sdpa_dynamics.metrics import compute_attention_metrics

        T = 16
        attn = _make_causal_uniform(1, 2, T)
        m = compute_attention_metrics(attn)
        e2e.assert_finite_json_serializable(m, context="causal_uniform")

        expected_entropy_all = sum(math.log(i + 1) for i in range(T)) / T
        expected_entropy_nontrivial = sum(math.log(i + 1) for i in range(1, T)) / (T - 1)
        expected_ipr_all = sum(1.0 / (i + 1) for i in range(T)) / T
        expected_ipr_nontrivial = sum(1.0 / (i + 1) for i in range(1, T)) / (T - 1)
        assert (
            math.isclose(m["attn_entropy_mean"], expected_entropy_all, rel_tol=1e-4, abs_tol=1e-4)
            or math.isclose(
                m["attn_entropy_mean"], expected_entropy_nontrivial, rel_tol=1e-4, abs_tol=1e-4
            )
        ), (
            f"attn_entropy_mean={m['attn_entropy_mean']} matched neither all-rows "
            f"({expected_entropy_all}) nor non-trivial causal-rows ({expected_entropy_nontrivial})"
        )
        assert (
            math.isclose(m["attn_ipr_mean"], expected_ipr_all, rel_tol=1e-4, abs_tol=1e-4)
            or math.isclose(m["attn_ipr_mean"], expected_ipr_nontrivial, rel_tol=1e-4, abs_tol=1e-4)
        ), (
            f"attn_ipr_mean={m['attn_ipr_mean']} matched neither all-rows "
            f"({expected_ipr_all}) nor non-trivial causal-rows ({expected_ipr_nontrivial})"
        )

    def test_delta_peaked_attention_zero_entropy_and_unit_herfindahl(self) -> None:
        from sdpa_dynamics.metrics import compute_attention_metrics

        T = 16
        attn = _make_causal_delta_bos(1, 2, T)
        m = compute_attention_metrics(attn)
        e2e.assert_finite_json_serializable(m, context="delta_peaked")

        assert abs(m["attn_entropy_mean"]) < 1e-5
        assert math.isclose(m["general_sink_herfindahl"], 1.0, abs_tol=1e-5)
        assert math.isclose(m["attn_ipr_mean"], 1.0, abs_tol=1e-5)
        assert math.isclose(m["sink1_mean"], 1.0, abs_tol=1e-5)
        assert math.isclose(m["sink1_frac_heads"], 1.0, abs_tol=1e-5)

    def test_causal_uniform_vs_peaked_ordering(self) -> None:
        from sdpa_dynamics.metrics import compute_attention_metrics

        m_unif = compute_attention_metrics(_make_causal_uniform(1, 2, 12))
        m_peak = compute_attention_metrics(_make_causal_delta_bos(1, 2, 12))

        assert m_unif["attn_entropy_mean"] > m_peak["attn_entropy_mean"]
        assert m_unif["attn_ipr_mean"] < m_peak["attn_ipr_mean"]


# ---------------------------------------------------------------------------
# 6. Spectral Corner Cases & Batch Duplication Invariance
# ---------------------------------------------------------------------------


@pytest.mark.tier2
class TestSpectralAndBatchInvariance:
    def test_value_spectral_alignment_zero_and_rotation_matrices(self) -> None:
        import torch
        from sdpa_dynamics.metrics import compute_value_spectral_alignment

        torch.manual_seed(106)
        h = torch.randn(1, 6, 4)

        m_zero = compute_value_spectral_alignment(h, torch.zeros(4, 4))
        e2e.assert_finite_json_serializable(m_zero, context="spec_zero")
        assert abs(m_zero["v_lambda_max_real"]) < 1e-5
        assert abs(m_zero["v_spectral_gap"]) < 1e-5

        # 2D block rotation matrix (purely complex eigenvalues)
        rot = torch.tensor(
            [
                [0.0, -1.0, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, -2.0],
                [0.0, 0.0, 2.0, 0.0],
            ],
            dtype=torch.float32,
        )
        m_rot = compute_value_spectral_alignment(h, rot)
        e2e.assert_finite_json_serializable(m_rot, context="spec_rotation")

    def test_batch_duplication_invariance(self) -> None:
        import torch
        from sdpa_dynamics.metrics import (
            compute_attention_metrics,
            compute_residual_geometry,
            compute_value_spectral_alignment,
            compute_value_transport_metrics,
        )

        torch.manual_seed(107)
        T, H, d = 8, 2, 12
        raw = torch.randn(1, H, T, T)
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
        logits1 = raw.masked_fill(mask, float("-inf"))
        attn1 = torch.softmax(logits1, dim=-1)
        vals1 = torch.randn(1, H, T, 6)
        hid1 = torch.randn(1, T, d)
        w_ov = torch.randn(d, d)

        logits4 = logits1.expand(4, -1, -1, -1).clone()
        attn4 = attn1.expand(4, -1, -1, -1).clone()
        vals4 = vals1.expand(4, -1, -1, -1).clone()
        hid4 = hid1.expand(4, -1, -1).clone()

        pairs = [
            (
                compute_attention_metrics(attn1, logits=logits1),
                compute_attention_metrics(attn4, logits=logits4),
            ),
            (
                compute_value_transport_metrics(attn1, vals1),
                compute_value_transport_metrics(attn4, vals4),
            ),
            (
                compute_residual_geometry(hid1),
                compute_residual_geometry(hid4),
            ),
            (
                compute_value_spectral_alignment(hid1, w_ov),
                compute_value_spectral_alignment(hid4, w_ov),
            ),
        ]
        for m1, m4 in pairs:
            for key in m1:
                assert math.isclose(m1[key], m4[key], rel_tol=1e-4, abs_tol=1e-5), key


# ---------------------------------------------------------------------------
# 7. Invalid Config Arguments & Shape Validation
# ---------------------------------------------------------------------------


@pytest.mark.tier2
class TestInvalidInputsAndErrors:
    def test_invalid_optimizer_name(self) -> None:
        from sdpa_dynamics.models import TinyTransformerConfig
        from sdpa_dynamics.optimizers import build_optimizer

        model = e2e.build_tiny_transformer(
            TinyTransformerConfig(vocab_size=16, max_seq_len=8, n_layers=1, d_model=16, n_heads=2)
        )
        with pytest.raises((ValueError, KeyError)):
            build_optimizer(model, name="nonexistent_opt", lr=1e-3)

    def test_invalid_norm_type(self) -> None:
        from sdpa_dynamics.models import TinyTransformerConfig

        with pytest.raises((ValueError, KeyError)):
            cfg = TinyTransformerConfig(
                vocab_size=16, max_seq_len=8, n_layers=1, d_model=16, n_heads=2, norm_type="batch_norm_invalid"
            )
            e2e.build_tiny_transformer(cfg)

    def test_invalid_d_model_not_divisible_by_heads(self) -> None:
        from sdpa_dynamics.models import TinyTransformerConfig

        with pytest.raises((ValueError, AssertionError)):
            cfg = TinyTransformerConfig(
                vocab_size=16, max_seq_len=8, n_layers=1, d_model=30, n_heads=4
            )
            e2e.build_tiny_transformer(cfg)

    def test_invalid_sim_value_and_norm_modes(self) -> None:
        from sdpa_dynamics.theory_sim import SimConfig, run_sdpa_dynamics

        with pytest.raises((ValueError, KeyError)):
            run_sdpa_dynamics(SimConfig(n_tokens=4, dim=4, steps=2, value_mode="invalid_v"))

        with pytest.raises((ValueError, KeyError)):
            run_sdpa_dynamics(SimConfig(n_tokens=4, dim=4, steps=2, norm_mode="invalid_norm"))

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"steps": -5},
            {"n_tokens": 0},
            {"dim": 0},
            {"dt": -0.1},
            {"beta": float("nan")},
        ],
    )
    def test_invalid_sim_numeric_params(self, kwargs: dict) -> None:
        from sdpa_dynamics.theory_sim import SimConfig, run_sdpa_dynamics

        base = {"n_tokens": 4, "dim": 4, "steps": 2}
        base.update(kwargs)
        with pytest.raises((ValueError, TypeError)):
            run_sdpa_dynamics(SimConfig(**base))

    def test_invalid_metric_tensor_shapes(self) -> None:
        import torch
        from sdpa_dynamics.metrics import (
            compute_attention_metrics,
            compute_residual_geometry,
            compute_value_spectral_alignment,
            compute_value_transport_metrics,
        )

        with pytest.raises((ValueError, TypeError)):
            compute_attention_metrics(torch.ones(8, 8))

        with pytest.raises((ValueError, TypeError)):
            compute_attention_metrics(torch.ones(1, 2, 8, 6))

        with pytest.raises((ValueError, TypeError)):
            compute_value_transport_metrics(torch.ones(1, 2, 8, 8), torch.ones(1, 2, 6, 4))

        with pytest.raises((ValueError, TypeError)):
            compute_residual_geometry(torch.ones(8, 16))

        with pytest.raises((ValueError, TypeError)):
            compute_value_spectral_alignment(torch.ones(1, 6, 8), torch.ones(8, 6))
