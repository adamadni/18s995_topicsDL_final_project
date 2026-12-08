"""Tier 1 E2E Tests: Isolated happy-path contract verification for Features F1-F11.

Derived strictly from PROJECT.md Interface Contracts 1-5 and ORIGINAL_REQUEST.md.
Uses tiny CPU-safe tensor shapes and zero network access.
"""

from __future__ import annotations

import inspect
import math
import subprocess
import sys
from pathlib import Path

import pytest

_E2E_DIR = str(Path(__file__).resolve().parent)
if _E2E_DIR not in sys.path:
    sys.path.insert(0, _E2E_DIR)

import conftest as e2e

ATTN_BASE_KEYS = (
    "sink1_mean",
    "sink1_frac_heads",
    "general_sink_herfindahl",
    "general_sink_top1_non_bos",
    "general_sink_top3_mass",
    "secondary_sink_max_non_bos",
    "attn_entropy_mean",
    "attn_entropy_non_bos",
    "attn_ipr_mean",
)
ATTN_LOGIT_KEYS = ("logit_spread_allrows", "logit_gap_allrows")
VALUE_TRANSPORT_KEYS = (
    "rho_v_sink",
    "sink_update_ratio",
    "frac_nop_heads",
    "frac_broadcast_heads",
)
RESIDUAL_GEOM_KEYS = (
    "erank_all",
    "erank_non_bos",
    "cosine_non_bos_mean",
    "cosine_to_bos_mean",
    "bos_norm_ratio",
    "channel_kurtosis_all",
    "channel_kurtosis_non_bos",
    "anisotropy_top1_sv_ratio_all",
    "anisotropy_top1_sv_ratio_non_bos",
)
SPECTRAL_ALIGN_KEYS = (
    "v_lambda_max_real",
    "v_spectral_gap",
    "non_bos_eigenvector_alignment",
)
SIM_STEP_KEYS = (
    "step",
    "t",
    "cosine_non_bos_mean",
    "cosine_to_bos_mean",
    "erank_all",
    "erank_non_bos",
    "attn_entropy_mean",
    "attn_ipr_mean",
    "sink1_mean",
    "token0_drift",
)


def _make_causal_attn_from_logits(logits):
    """Apply causal lower-triangular mask and softmax to (B, H, T, T) logits."""
    import torch

    T = logits.shape[-1]
    mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=logits.device), diagonal=1)
    masked = logits.masked_fill(mask, float("-inf"))
    attn = torch.softmax(masked, dim=-1)
    return attn, masked


def _make_causal_attn_with_sink(B: int, H: int, T: int, sink_masses: list[float]):
    """Construct exact causal lower-triangular attention with specified token-0 mass per head."""
    import torch

    assert len(sink_masses) == H
    attn = torch.zeros(B, H, T, T, dtype=torch.float32)
    for h, m0 in enumerate(sink_masses):
        attn[:, h, 0, 0] = 1.0
        for i in range(1, T):
            attn[:, h, i, 0] = m0
            rem = (1.0 - m0) / i
            attn[:, h, i, 1 : i + 1] = rem
    return attn


# ---------------------------------------------------------------------------
# 1. Environment & Core Imports (F1)
# ---------------------------------------------------------------------------


@pytest.mark.tier1
class TestEnvironmentAndImports:
    def test_core_package_imports_and_cpu_threads(self) -> None:
        import torch
        import transformers
        import sdpa_dynamics
        import sdpa_dynamics.metrics
        import sdpa_dynamics.models
        import sdpa_dynamics.optimizers
        import sdpa_dynamics.probe_hf
        import sdpa_dynamics.theory_sim

        torch.set_num_threads(2)
        assert torch.get_num_threads() == 2
        assert hasattr(sdpa_dynamics.metrics, "compute_attention_metrics")
        assert hasattr(sdpa_dynamics.theory_sim, "run_sdpa_dynamics")
        assert hasattr(sdpa_dynamics.optimizers, "build_optimizer")
        assert hasattr(sdpa_dynamics.probe_hf, "probe_hf_model")
        assert hasattr(transformers, "__version__")


# ---------------------------------------------------------------------------
# 2. Attention Metrics (F2, F4 — Contract 1)
# ---------------------------------------------------------------------------


@pytest.mark.tier1
class TestAttentionMetrics:
    def test_attention_metrics_keys_types_and_ranges_no_logits(self) -> None:
        import torch
        from sdpa_dynamics.metrics import compute_attention_metrics

        torch.manual_seed(0)
        B, H, T = 2, 4, 8
        raw_logits = torch.randn(B, H, T, T)
        attn, _ = _make_causal_attn_from_logits(raw_logits)

        m = compute_attention_metrics(attn)
        e2e.assert_valid_metric_dict(m, ATTN_BASE_KEYS, context="attn_metrics_no_logits")

        assert 0.0 <= m["sink1_mean"] <= 1.0
        assert 0.0 <= m["sink1_frac_heads"] <= 1.0
        assert 1.0 / T - 1e-5 <= m["general_sink_herfindahl"] <= 1.0 + 1e-5
        assert 0.0 <= m["general_sink_top1_non_bos"] <= 1.0 + 1e-5
        assert 0.0 <= m["general_sink_top3_mass"] <= 1.0 + 1e-5
        assert 0.0 <= m["secondary_sink_max_non_bos"] <= 1.0 + 1e-5
        assert 0.0 <= m["attn_entropy_mean"] <= math.log(T) + 1e-5
        assert 0.0 <= m["attn_entropy_non_bos"] <= math.log(T) + 1e-5
        assert 1.0 / T - 1e-5 <= m["attn_ipr_mean"] <= 1.0 + 1e-5

    def test_attention_metrics_with_logits_content_spread_scaling(self) -> None:
        import torch
        from sdpa_dynamics.metrics import compute_attention_metrics

        torch.manual_seed(1)
        B, H, T = 2, 4, 8
        raw_logits = torch.randn(B, H, T, T)
        attn1, _ = _make_causal_attn_from_logits(raw_logits)
        attn2, _ = _make_causal_attn_from_logits(2.0 * raw_logits)

        m1 = compute_attention_metrics(attn1, logits=raw_logits)
        m2 = compute_attention_metrics(attn2, logits=2.0 * raw_logits)
        e2e.assert_valid_metric_dict(
            m1, ATTN_BASE_KEYS + ATTN_LOGIT_KEYS, context="attn_metrics_1x"
        )
        e2e.assert_valid_metric_dict(
            m2, ATTN_BASE_KEYS + ATTN_LOGIT_KEYS, context="attn_metrics_2x"
        )

        assert m1["logit_spread_allrows"] > 0.0
        assert math.isclose(m2["logit_spread_allrows"], 2.0 * m1["logit_spread_allrows"], rel_tol=1e-3, abs_tol=1e-4)
        assert m2["attn_entropy_mean"] < m1["attn_entropy_mean"]

    def test_attention_metrics_sink_threshold_sensitivity(self) -> None:
        from sdpa_dynamics.metrics import compute_attention_metrics

        # Head 0 puts 0.60 on token 0 (rows i>=1, 1.0 on row 0 -> mean ~0.667)
        # Head 1 puts 0.05 on token 0 (rows i>=1, 1.0 on row 0 -> mean ~0.208)
        attn = _make_causal_attn_with_sink(B=1, H=2, T=6, sink_masses=[0.60, 0.05])

        m_mid = compute_attention_metrics(attn, sink_threshold=0.35)
        m_low = compute_attention_metrics(attn, sink_threshold=0.01)
        m_high = compute_attention_metrics(attn, sink_threshold=0.95)

        assert math.isclose(m_mid["sink1_frac_heads"], 0.5, abs_tol=1e-6)
        assert math.isclose(m_low["sink1_frac_heads"], 1.0, abs_tol=1e-6)
        assert math.isclose(m_high["sink1_frac_heads"], 0.0, abs_tol=1e-6)

    def test_attention_metrics_accepts_numpy_and_float64(self) -> None:
        import torch
        from sdpa_dynamics.metrics import compute_attention_metrics

        torch.manual_seed(2)
        attn_f32, masked_f32 = _make_causal_attn_from_logits(torch.randn(2, 3, 6, 6))
        attn_f64 = attn_f32.double()
        masked_f64 = masked_f32.double()
        attn_np = attn_f32.numpy()
        masked_np = masked_f32.numpy()

        m_f32 = compute_attention_metrics(attn_f32, logits=masked_f32)
        m_f64 = compute_attention_metrics(attn_f64, logits=masked_f64)
        m_np = compute_attention_metrics(attn_np, logits=masked_np)

        for key in ATTN_BASE_KEYS + ATTN_LOGIT_KEYS:
            assert math.isclose(m_f32[key], m_f64[key], rel_tol=1e-4, abs_tol=1e-5), key
            assert math.isclose(m_f32[key], m_np[key], rel_tol=1e-4, abs_tol=1e-5), key


# ---------------------------------------------------------------------------
# 3. Value Transport Metrics (F3 — Contract 1)
# ---------------------------------------------------------------------------


@pytest.mark.tier1
class TestValueTransportMetrics:
    def test_nop_vs_broadcast_sink_classification(self) -> None:
        import torch
        from sdpa_dynamics.metrics import compute_value_transport_metrics

        torch.manual_seed(3)
        B, H, T, d_v = 1, 4, 8, 16
        attn = _make_causal_attn_with_sink(B, H, T, sink_masses=[0.85] * H)

        base_v = torch.randn(B, H, T, d_v)
        base_v = base_v / base_v.norm(dim=-1, keepdim=True)

        v_nop = base_v.clone()
        v_nop[:, :, 0, :] *= 0.1  # ||v_0|| = 0.1, ||v_{j>0}|| = 1.0

        v_broad = base_v.clone()
        v_broad[:, :, 0, :] *= 2.0  # ||v_0|| = 2.0, ||v_{j>0}|| = 1.0

        m_nop = compute_value_transport_metrics(attn, v_nop, sink_idx=0)
        m_broad = compute_value_transport_metrics(attn, v_broad, sink_idx=0)

        e2e.assert_valid_metric_dict(m_nop, VALUE_TRANSPORT_KEYS, context="value_nop")
        e2e.assert_valid_metric_dict(m_broad, VALUE_TRANSPORT_KEYS, context="value_broad")

        assert math.isclose(m_nop["rho_v_sink"], 0.1, rel_tol=1e-3, abs_tol=1e-3)
        assert math.isclose(m_nop["frac_nop_heads"], 1.0, abs_tol=1e-6)
        assert math.isclose(m_nop["frac_broadcast_heads"], 0.0, abs_tol=1e-6)

        assert math.isclose(m_broad["rho_v_sink"], 2.0, rel_tol=1e-3, abs_tol=1e-3)
        assert math.isclose(m_broad["frac_broadcast_heads"], 1.0, abs_tol=1e-6)
        assert math.isclose(m_broad["frac_nop_heads"], 0.0, abs_tol=1e-6)
        assert m_broad["sink_update_ratio"] > m_nop["sink_update_ratio"]

    def test_mixed_nop_broadcast_and_non_sink_heads(self) -> None:
        import torch
        from sdpa_dynamics.metrics import compute_value_transport_metrics

        torch.manual_seed(4)
        B, H, T, d_v = 1, 4, 8, 12
        # Head 0: sink (0.85) + small v0 -> NOP
        # Head 1: sink (0.85) + large v0 -> Broadcast
        # Heads 2-3: low sink mass (0.05) -> non-sink
        attn = _make_causal_attn_with_sink(B, H, T, sink_masses=[0.85, 0.85, 0.05, 0.05])
        v = torch.randn(B, H, T, d_v)
        v = v / v.norm(dim=-1, keepdim=True)
        v[:, 0, 0, :] *= 0.1
        v[:, 1, 0, :] *= 1.5

        m = compute_value_transport_metrics(attn, v, sink_idx=0)
        e2e.assert_valid_metric_dict(m, VALUE_TRANSPORT_KEYS, context="value_mixed")
        assert math.isclose(m["frac_nop_heads"], 0.25, abs_tol=1e-6)
        assert math.isclose(m["frac_broadcast_heads"], 0.25, abs_tol=1e-6)

    def test_custom_sink_idx_and_numpy_input(self) -> None:
        import torch
        from sdpa_dynamics.metrics import compute_value_transport_metrics

        torch.manual_seed(5)
        B, H, T, d_v = 1, 2, 8, 8
        attn = _make_causal_attn_with_sink(B, H, T, sink_masses=[0.2, 0.2])
        v = torch.randn(B, H, T, d_v)
        v = v / v.norm(dim=-1, keepdim=True)
        v[:, :, 2, :] *= 0.2

        m_t = compute_value_transport_metrics(attn, v, sink_idx=2)
        m_np = compute_value_transport_metrics(attn.numpy(), v.numpy(), sink_idx=2)

        e2e.assert_valid_metric_dict(m_t, VALUE_TRANSPORT_KEYS, context="value_sink_idx2")
        assert math.isclose(m_t["rho_v_sink"], 0.2, rel_tol=1e-3, abs_tol=1e-3)
        for key in VALUE_TRANSPORT_KEYS:
            assert math.isclose(m_t[key], m_np[key], rel_tol=1e-4, abs_tol=1e-5), key


# ---------------------------------------------------------------------------
# 4. Residual Geometry Metrics (F5 — Contract 1)
# ---------------------------------------------------------------------------


@pytest.mark.tier1
class TestResidualGeometryMetrics:
    def test_residual_geometry_orthonormal_tokens(self) -> None:
        import torch
        from sdpa_dynamics.metrics import compute_residual_geometry

        T, d = 8, 16
        h = torch.eye(T, d, dtype=torch.float32).unsqueeze(0)  # (1, 8, 16) orthonormal rows

        m = compute_residual_geometry(h, bos_idx=0)
        e2e.assert_valid_metric_dict(m, RESIDUAL_GEOM_KEYS, context="residual_orthonormal")

        assert math.isclose(m["erank_all"], float(T), rel_tol=1e-3, abs_tol=1e-3)
        assert math.isclose(m["erank_non_bos"], float(T - 1), rel_tol=1e-3, abs_tol=1e-3)
        assert abs(m["cosine_non_bos_mean"]) < 1e-4
        assert abs(m["cosine_to_bos_mean"]) < 1e-4
        assert math.isclose(m["bos_norm_ratio"], 1.0, rel_tol=1e-4, abs_tol=1e-4)
        assert 0.0 < m["anisotropy_top1_sv_ratio_all"] <= 1.0

    def test_residual_geometry_rank1_collapsed_tokens(self) -> None:
        import torch
        from sdpa_dynamics.metrics import compute_residual_geometry

        T, d = 8, 16
        u = torch.zeros(d, dtype=torch.float32)
        u[0] = 1.0
        h = u.view(1, 1, d).expand(1, T, d).clone()

        m = compute_residual_geometry(h, bos_idx=0)
        e2e.assert_valid_metric_dict(m, RESIDUAL_GEOM_KEYS, context="residual_rank1")

        assert math.isclose(m["erank_all"], 1.0, rel_tol=1e-3, abs_tol=1e-3)
        assert math.isclose(m["erank_non_bos"], 1.0, rel_tol=1e-3, abs_tol=1e-3)
        assert math.isclose(m["cosine_non_bos_mean"], 1.0, rel_tol=1e-4, abs_tol=1e-4)
        assert math.isclose(m["cosine_to_bos_mean"], 1.0, rel_tol=1e-4, abs_tol=1e-4)
        assert math.isclose(m["anisotropy_top1_sv_ratio_all"], 1.0, rel_tol=1e-4, abs_tol=1e-4)
        assert math.isclose(m["anisotropy_top1_sv_ratio_non_bos"], 1.0, rel_tol=1e-4, abs_tol=1e-4)

    def test_residual_geometry_ranges_and_numpy_input(self) -> None:
        import torch
        from sdpa_dynamics.metrics import compute_residual_geometry

        torch.manual_seed(6)
        B, T, d = 2, 10, 12
        h = torch.randn(B, T, d)

        m_t = compute_residual_geometry(h)
        m_np = compute_residual_geometry(h.numpy())
        e2e.assert_valid_metric_dict(m_t, RESIDUAL_GEOM_KEYS, context="residual_rand")

        assert 1.0 - 1e-4 <= m_t["erank_all"] <= min(T, d) + 1e-4
        assert 1.0 - 1e-4 <= m_t["erank_non_bos"] <= min(T - 1, d) + 1e-4
        assert -1.0 - 1e-4 <= m_t["cosine_non_bos_mean"] <= 1.0 + 1e-4
        assert -1.0 - 1e-4 <= m_t["cosine_to_bos_mean"] <= 1.0 + 1e-4
        assert m_t["bos_norm_ratio"] > 0.0
        for key in RESIDUAL_GEOM_KEYS:
            assert math.isclose(m_t[key], m_np[key], rel_tol=1e-4, abs_tol=1e-5), key


# ---------------------------------------------------------------------------
# 5. Value Spectral Alignment (F5 — Contract 1)
# ---------------------------------------------------------------------------


@pytest.mark.tier1
class TestValueSpectralAlignment:
    def test_spectral_alignment_diagonal_aligned_vs_orthogonal(self) -> None:
        import torch
        from sdpa_dynamics.metrics import compute_value_spectral_alignment

        w_ov = torch.diag(torch.tensor([5.0, 2.0, 1.0, 0.5], dtype=torch.float32))
        B, T, d = 1, 6, 4

        h_aligned = torch.zeros(B, T, d)
        h_aligned[:, 0, 3] = 1.0  # BOS along e_3
        h_aligned[:, 1:, 0] = 1.0  # non-BOS along top eigenvector e_0

        h_orth = torch.zeros(B, T, d)
        h_orth[:, 0, 0] = 1.0
        h_orth[:, 1:, 1] = 1.0  # non-BOS along e_1 orthogonal to e_0

        m_aligned = compute_value_spectral_alignment(h_aligned, w_ov, bos_idx=0)
        m_orth = compute_value_spectral_alignment(h_orth, w_ov, bos_idx=0)
        m_np = compute_value_spectral_alignment(h_aligned.numpy(), w_ov.numpy(), bos_idx=0)

        e2e.assert_valid_metric_dict(m_aligned, SPECTRAL_ALIGN_KEYS, context="spec_aligned")
        e2e.assert_valid_metric_dict(m_orth, SPECTRAL_ALIGN_KEYS, context="spec_orth")

        assert math.isclose(m_aligned["v_lambda_max_real"], 5.0, rel_tol=1e-4, abs_tol=1e-4)
        assert math.isclose(m_aligned["v_spectral_gap"], 3.0, rel_tol=1e-4, abs_tol=1e-4)
        assert math.isclose(m_aligned["non_bos_eigenvector_alignment"], 1.0, rel_tol=1e-4, abs_tol=1e-4)
        assert abs(m_orth["non_bos_eigenvector_alignment"]) < 1e-4

        for key in SPECTRAL_ALIGN_KEYS:
            assert math.isclose(m_aligned[key], m_np[key], rel_tol=1e-4, abs_tol=1e-5), key


# ---------------------------------------------------------------------------
# 6. Theory Simulator (F6, F9 — Contract 2)
# ---------------------------------------------------------------------------


@pytest.mark.tier1
class TestTheorySimulator:
    def test_sim_default_schema_and_determinism(self) -> None:
        from sdpa_dynamics.theory_sim import SimConfig, run_sdpa_dynamics

        cfg = SimConfig(n_tokens=8, dim=8, steps=10, dt=0.25, beta=1.0, seed=42)
        res1 = run_sdpa_dynamics(cfg)
        res2 = run_sdpa_dynamics(cfg)

        assert isinstance(res1, dict)
        assert {"config", "trajectory", "final"}.issubset(res1.keys())
        e2e.assert_finite_json_serializable(res1, context="theory_sim_default")
        assert len(res1["trajectory"]) >= 10

        for idx, step_dict in enumerate(res1["trajectory"]):
            e2e.assert_valid_metric_dict(
                step_dict, SIM_STEP_KEYS, context=f"step[{idx}]", allow_int_keys=("step",)
            )
        e2e.assert_valid_metric_dict(
            res1["final"], SIM_STEP_KEYS, context="final", allow_int_keys=("step",)
        )

        for key in SIM_STEP_KEYS:
            assert math.isclose(
                float(res1["final"][key]), float(res2["final"][key]), rel_tol=1e-6, abs_tol=1e-7
            ), f"Non-deterministic final[{key!r}]"

    @pytest.mark.parametrize("causal", [True, False])
    def test_sim_causal_and_bidirectional(self, causal: bool) -> None:
        from sdpa_dynamics.theory_sim import SimConfig, run_sdpa_dynamics

        res = run_sdpa_dynamics(SimConfig(n_tokens=8, dim=8, steps=8, causal=causal, seed=7))
        e2e.assert_finite_json_serializable(res, context=f"sim_causal_{causal}")
        e2e.assert_valid_metric_dict(
            res["final"], SIM_STEP_KEYS, context=f"sim_causal_{causal}_final", allow_int_keys=("step",)
        )

    @pytest.mark.parametrize(
        "value_mode",
        ["identity", "symmetric_pos", "symmetric_neg", "random_ortho", "random_gauss"],
    )
    def test_sim_all_value_modes(self, value_mode: str) -> None:
        from sdpa_dynamics.theory_sim import SimConfig, run_sdpa_dynamics

        res = run_sdpa_dynamics(
            SimConfig(n_tokens=8, dim=8, steps=8, value_mode=value_mode, seed=11)
        )
        e2e.assert_finite_json_serializable(res, context=f"sim_value_{value_mode}")
        e2e.assert_valid_metric_dict(
            res["final"], SIM_STEP_KEYS, context=f"sim_value_{value_mode}_final", allow_int_keys=("step",)
        )

    @pytest.mark.parametrize("norm_mode", ["sphere", "pre_ln", "post_ln", "none"])
    def test_sim_all_norm_modes(self, norm_mode: str) -> None:
        from sdpa_dynamics.theory_sim import SimConfig, run_sdpa_dynamics

        res = run_sdpa_dynamics(
            SimConfig(n_tokens=8, dim=8, steps=8, norm_mode=norm_mode, seed=13)
        )
        e2e.assert_finite_json_serializable(res, context=f"sim_norm_{norm_mode}")
        e2e.assert_valid_metric_dict(
            res["final"], SIM_STEP_KEYS, context=f"sim_norm_{norm_mode}_final", allow_int_keys=("step",)
        )

    def test_sim_nop_sink_zero_v0_flag(self) -> None:
        from sdpa_dynamics.theory_sim import SimConfig, run_sdpa_dynamics

        res = run_sdpa_dynamics(
            SimConfig(
                n_tokens=8, dim=8, steps=10, causal=True, nop_sink_zero_v0=True, seed=17
            )
        )
        e2e.assert_finite_json_serializable(res, context="sim_nop_v0")
        assert res["final"]["token0_drift"] < 1e-5


# ---------------------------------------------------------------------------
# 7. Tiny Causal Transformer (F7 — Contract 3)
# ---------------------------------------------------------------------------


@pytest.mark.tier1
class TestTinyTransformer:
    @pytest.mark.parametrize("norm_type", ["pre_ln", "pre_rmsnorm", "post_rmsnorm"])
    def test_forward_logits_and_diagnostics_all_norms(self, norm_type: str) -> None:
        import torch
        from sdpa_dynamics.models import TinyTransformerConfig

        torch.manual_seed(20)
        cfg = TinyTransformerConfig(
            vocab_size=32,
            max_seq_len=16,
            n_layers=2,
            d_model=32,
            n_heads=2,
            mlp_ratio=2,
            norm_type=norm_type,
        )
        model = e2e.build_tiny_transformer(cfg)
        input_ids = torch.randint(0, cfg.vocab_size, (2, 8))

        logits_only = model(input_ids, return_diagnostics=False)
        assert logits_only.shape == (2, 8, 32)
        assert torch.isfinite(logits_only).all()

        out = model(input_ids, return_diagnostics=True)
        lm_logits, diag = e2e.unpack_forward_diagnostics(out, n_layers=cfg.n_layers)
        assert lm_logits.shape == (2, 8, 32)
        assert torch.isfinite(lm_logits).all()

        upper_mask = torch.triu(torch.ones(8, 8, dtype=torch.bool), diagonal=1)
        for l_idx in range(cfg.n_layers):
            attn = diag["attentions"][l_idx]
            assert attn.shape == (2, 2, 8, 8)
            assert torch.allclose(attn.sum(dim=-1), torch.ones(2, 2, 8), atol=1e-4)
            assert attn[:, :, upper_mask].abs().max().item() < 1e-5
            assert diag["attn_logits"][l_idx].shape == (2, 2, 8, 8)
            assert diag["values"][l_idx].shape == (2, 2, 8, 16)

        for hs in diag["hidden_states"]:
            assert hs.shape == (2, 8, 32)
            assert torch.isfinite(hs).all()

    @pytest.mark.parametrize(
        "qk_norm,use_rope",
        [(False, True), (True, True), (False, False), (True, False)],
    )
    def test_qk_norm_and_rope_toggles(self, qk_norm: bool, use_rope: bool) -> None:
        import torch
        from sdpa_dynamics.models import TinyTransformerConfig

        torch.manual_seed(21)
        cfg = TinyTransformerConfig(
            vocab_size=32,
            max_seq_len=16,
            n_layers=2,
            d_model=32,
            n_heads=2,
            mlp_ratio=2,
            qk_norm=qk_norm,
            use_rope=use_rope,
        )
        model = e2e.build_tiny_transformer(cfg)
        input_ids = torch.randint(0, 32, (2, 8))
        out = model(input_ids, return_diagnostics=True)
        lm_logits, diag = e2e.unpack_forward_diagnostics(out, n_layers=2)
        assert torch.isfinite(lm_logits).all()
        assert torch.isfinite(diag["attentions"][0]).all()

    def test_beta_scale_affects_attention_sharpness(self) -> None:
        import torch
        from sdpa_dynamics.metrics import compute_attention_metrics
        from sdpa_dynamics.models import TinyTransformerConfig

        torch.manual_seed(22)
        cfg1 = TinyTransformerConfig(
            vocab_size=32, max_seq_len=16, n_layers=2, d_model=32, n_heads=2, mlp_ratio=2, beta_scale=1.0
        )
        cfg3 = TinyTransformerConfig(
            vocab_size=32, max_seq_len=16, n_layers=2, d_model=32, n_heads=2, mlp_ratio=2, beta_scale=3.0
        )
        m1 = e2e.build_tiny_transformer(cfg1)
        m3 = e2e.build_tiny_transformer(cfg3)
        m3.load_state_dict(m1.state_dict())

        input_ids = torch.randint(0, 32, (2, 8))
        _, d1 = e2e.unpack_forward_diagnostics(m1(input_ids, return_diagnostics=True), n_layers=2)
        _, d3 = e2e.unpack_forward_diagnostics(m3(input_ids, return_diagnostics=True), n_layers=2)

        assert not torch.allclose(d1["attentions"][0], d3["attentions"][0])
        met1 = compute_attention_metrics(d1["attentions"][0])
        met3 = compute_attention_metrics(d3["attentions"][0])
        assert met3["attn_entropy_mean"] < met1["attn_entropy_mean"]


# ---------------------------------------------------------------------------
# 8. Optimizers (F7, F11 — Contract 3)
# ---------------------------------------------------------------------------


@pytest.mark.tier1
class TestOptimizers:
    @pytest.mark.parametrize("opt_name", ["adamw", "sgd", "muon", "adamh"])
    def test_build_optimizer_all_variants_step_cleanly(self, opt_name: str) -> None:
        import torch
        import torch.nn.functional as F
        from sdpa_dynamics.models import TinyTransformerConfig
        from sdpa_dynamics.optimizers import build_optimizer

        torch.manual_seed(30)
        cfg = TinyTransformerConfig(
            vocab_size=32, max_seq_len=16, n_layers=2, d_model=32, n_heads=2, mlp_ratio=2
        )
        model = e2e.build_tiny_transformer(cfg)
        opt = build_optimizer(model, name=opt_name, lr=1e-2, weight_decay=0.01)
        assert isinstance(opt, torch.optim.Optimizer)

        before = [p.detach().clone() for p in model.parameters()]
        input_ids = torch.randint(0, 32, (2, 8))
        targets = torch.randint(0, 32, (2, 8))

        for _ in range(2):
            opt.zero_grad()
            logits = model(input_ids, return_diagnostics=False)
            loss = F.cross_entropy(logits.reshape(-1, 32), targets.reshape(-1))
            assert torch.isfinite(loss).item()
            loss.backward()
            opt.step()

        any_changed = False
        for p0, p1 in zip(before, model.parameters()):
            assert torch.isfinite(p1).all()
            if not torch.equal(p0, p1.detach()):
                any_changed = True
        assert any_changed, f"Optimizer {opt_name} did not update any parameters"

    def test_adamh_preserves_2d_hidden_frobenius_norms(self) -> None:
        import torch
        import torch.nn.functional as F
        from sdpa_dynamics.models import TinyTransformerConfig
        from sdpa_dynamics.optimizers import build_optimizer

        torch.manual_seed(31)
        cfg = TinyTransformerConfig(
            vocab_size=32, max_seq_len=16, n_layers=2, d_model=32, n_heads=2, mlp_ratio=2
        )
        model = e2e.build_tiny_transformer(cfg)
        opt = build_optimizer(model, name="adamh", lr=1e-2, weight_decay=0.01)

        input_ids = torch.randint(0, 32, (2, 8))
        targets = torch.randint(0, 32, (2, 8))

        def _train_step() -> None:
            opt.zero_grad()
            logits = model(input_ids, return_diagnostics=False)
            loss = F.cross_entropy(logits.reshape(-1, 32), targets.reshape(-1))
            loss.backward()
            opt.step()

        # 1 warm-up step so any initial hyperball projection is established
        _train_step()

        excluded = ("emb", "embed", "wte", "wpe", "head", "lm_head")
        hidden_2d = [
            (name, p)
            for name, p in model.named_parameters()
            if p.ndim == 2 and p.requires_grad and not any(tok in name.lower() for tok in excluded)
        ]
        assert len(hidden_2d) >= 2, "Expected at least two 2D hidden weight matrices"

        norms_before = {name: p.detach().norm().item() for name, p in hidden_2d}
        weights_before = {name: p.detach().clone() for name, p in hidden_2d}

        for _ in range(3):
            _train_step()

        moved_count = 0
        for name, p in hidden_2d:
            norm_after = p.detach().norm().item()
            assert math.isclose(norm_after, norms_before[name], rel_tol=1e-3, abs_tol=1e-4), (
                f"AdamH did not preserve Frobenius norm of {name}: "
                f"{norms_before[name]:.6f} -> {norm_after:.6f}"
            )
            if not torch.allclose(p.detach(), weights_before[name], atol=1e-7):
                moved_count += 1
        assert moved_count >= 1, "AdamH hidden weights did not move on the Frobenius sphere"


# ---------------------------------------------------------------------------
# 9. HuggingFace Probing Harness Contract (F8, F10 — Contract 4)
# ---------------------------------------------------------------------------


@pytest.mark.tier1
class TestProbeHFContract:
    def test_probe_hf_model_signature(self) -> None:
        from sdpa_dynamics.probe_hf import probe_hf_model

        sig = inspect.signature(probe_hf_model)
        params = sig.parameters
        expected_defaults = {
            "revision": "main",
            "dtype": "float32",
            "max_length": 128,
            "beta_multiplier": 1.0,
            "ablate_bos": False,
        }
        assert "model_id" in params
        assert "prompts" in params
        for name, default_val in expected_defaults.items():
            assert name in params, f"probe_hf_model missing parameter {name!r}"
            assert params[name].default == default_val, (
                f"probe_hf_model[{name!r}] default={params[name].default!r}, expected {default_val!r}"
            )

    def test_probe_hf_model_tiny_local_offline_model(self, tmp_path: Path) -> None:
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast
        from sdpa_dynamics.probe_hf import probe_hf_model

        vocab = {"<|endoftext|>": 0, "<|pad|>": 1, "a": 2, "b": 3, "c": 4, "d": 5, "e": 6, "f": 7}
        tok_backend = Tokenizer(WordLevel(vocab=vocab, unk_token="<|endoftext|>"))
        tok_backend.pre_tokenizer = Whitespace()
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=tok_backend,
            bos_token="<|endoftext|>",
            eos_token="<|endoftext|>",
            pad_token="<|pad|>",
            unk_token="<|endoftext|>",
        )

        model_dir = tmp_path / "tiny_gpt2"
        model_dir.mkdir()
        cfg = GPT2Config(
            vocab_size=len(vocab),
            n_positions=32,
            n_embd=32,
            n_layer=2,
            n_head=2,
            bos_token_id=0,
            eos_token_id=0,
        )
        model = GPT2LMHeadModel(cfg)
        model.save_pretrained(model_dir)
        tokenizer.save_pretrained(model_dir)

        res = probe_hf_model(
            model_id=str(model_dir),
            prompts=["a b c d e f"],
            dtype="float32",
            max_length=16,
        )
        assert isinstance(res, dict) and len(res) > 0
        e2e.assert_finite_json_serializable(res, context="probe_hf_baseline")

        res_beta = probe_hf_model(
            model_id=str(model_dir),
            prompts=["a b c d e f"],
            dtype="float32",
            max_length=16,
            beta_multiplier=2.0,
        )
        e2e.assert_finite_json_serializable(res_beta, context="probe_hf_beta2")

        res_ablate = probe_hf_model(
            model_id=str(model_dir),
            prompts=["a b c d e f"],
            dtype="float32",
            max_length=16,
            ablate_bos=True,
        )
        e2e.assert_finite_json_serializable(res_ablate, context="probe_hf_ablate_bos")


# ---------------------------------------------------------------------------
# 10. Experiment CLI Help Contract (F9, F10, F11 — Contract 5)
# ---------------------------------------------------------------------------


@pytest.mark.tier1
class TestExperimentCLIs:
    @pytest.mark.parametrize(
        "script_rel",
        [
            "experiments/run_theory_sim.py",
            "experiments/run_open_weights.py",
            "experiments/run_controlled_train.py",
        ],
    )
    def test_cli_scripts_exist_and_help_contract(
        self, project_root: Path, script_rel: str
    ) -> None:
        script = project_root / script_rel
        assert script.is_file(), f"Missing experiment CLI script: {script}"

        proc = subprocess.run(
            [sys.executable, str(script), "--help"],
            cwd=str(project_root),
            capture_output=True,
            text=True,
            timeout=15,
        )
        assert proc.returncode == 0, f"--help failed for {script_rel}: {proc.stderr}"
        assert "--quick" in proc.stdout, f"{script_rel} --help missing --quick"
        assert "--output-dir" in proc.stdout, f"{script_rel} --help missing --output-dir"
