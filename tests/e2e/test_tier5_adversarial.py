"""Tier 5: White-Box Adversarial Hardening & Regression E2E Tests.

Covers subtle numerical, boundary, invariance, exception-safety, and state-restoration
edge cases across ``sdpa_dynamics.{metrics,theory_sim,models,optimizers,probe_hf}``:
- Scale invariance & overflow guards for kurtosis and top-1 SV anisotropy
- Catastrophic cancellation elimination in value-transport sink update ratio
- Magnitude-scaled symmetry detection for small skew-symmetric W_OV matrices
- Graceful finite handling of NaN/Inf inputs in metrics and extreme dt overflow in theory_sim
- Degenerate metric boundaries (zero/negative weights, antipodal tokens, d=1, OOB indices)
- Theory simulator boundaries (steps=0, n_tokens=1, dim=1, negative beta, invalid configs)
- TinyCausalTransformer config/seq_len validation, beta=0 exact causal uniform, zero QK-Norm
- Muon zero-grad WD, tall/wide aspect scaling, 1D/3D rejection/routing, NS steps & Inf guard
- AdamH zero-norm, small-norm lr=0/lr>0 exact sphere retraction, radial grad, extreme WD
- probe_hf exception-path cleanup, model.training restoration, beta=0 + ablate_bos identities,
  and genuine empty/single-token prompts (including float32 empty tokenizer outputs)
"""

from __future__ import annotations

import json
import math
from typing import Any

import pytest
import torch
import torch.nn as nn
from transformers import GPT2Config, GPT2LMHeadModel, LlamaConfig, LlamaForCausalLM
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from sdpa_dynamics.metrics import (
    compute_attention_metrics,
    compute_residual_geometry,
    compute_value_spectral_alignment,
    compute_value_transport_metrics,
)
from sdpa_dynamics.models import TinyCausalTransformer, TinyTransformerConfig
from sdpa_dynamics.optimizers import (
    AdamH,
    Muon,
    build_optimizer,
    zeropower_via_newtonschulz5,
)
from sdpa_dynamics.probe_hf import probe_loaded_model
from sdpa_dynamics.theory_sim import SimConfig, run_sdpa_dynamics


def _assert_json_finite(obj: Any) -> None:
    """Verify object serializes strictly as RFC-8259 JSON with zero NaN/Inf floats."""
    encoded = json.dumps(obj, allow_nan=False)
    assert isinstance(encoded, str) and len(encoded) > 0


# ---------------------------------------------------------------------------
# Helpers for local HF models & genuine empty-tensor tokenizers (zero network)
# ---------------------------------------------------------------------------


def _make_tiny_gpt2() -> GPT2LMHeadModel:
    torch.manual_seed(101)
    cfg = GPT2Config(
        vocab_size=64,
        n_positions=32,
        n_embd=16,
        n_layer=2,
        n_head=2,
        resid_pdrop=0.0,
        embd_pdrop=0.0,
        attn_pdrop=0.0,
    )
    return GPT2LMHeadModel(cfg)


def _make_tiny_llama() -> LlamaForCausalLM:
    torch.manual_seed(102)
    cfg = LlamaConfig(
        vocab_size=64,
        max_position_embeddings=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
    )
    return LlamaForCausalLM(cfg)


class _EmptyCapableTokenizer:
    """Minimal deterministic tokenizer that genuinely returns empty (1, 0) tensors for ''."""

    def __init__(
        self,
        bos_token_id: int | None = 1,
        eos_token_id: int | None = 2,
        empty_dtype: torch.dtype = torch.float32,
    ) -> None:
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id
        self._empty_dtype = empty_dtype

    def __call__(
        self,
        text: str,
        return_tensors: str = "pt",
        truncation: bool = True,
        max_length: int = 32,
        add_special_tokens: bool = True,
    ) -> dict[str, torch.Tensor]:
        del return_tensors, add_special_tokens
        if text == "":
            ids = torch.empty((1, 0), dtype=self._empty_dtype)
        else:
            raw = [3 + (ord(ch) % 50) for ch in text]
            if truncation:
                raw = raw[:max_length]
            ids = torch.tensor([raw], dtype=torch.long)
        return {"input_ids": ids}


# ===========================================================================
# Part 1: metrics.py & theory_sim.py Adversarial Tests (7 tests)
# ===========================================================================


@pytest.mark.tier5
def test_residual_geometry_scale_invariance_kurtosis_and_anisotropy() -> None:
    """Kurtosis and top-1 SV anisotropy must be scale-invariant from 1e-8 to 1e160."""
    gen = torch.Generator(device="cpu").manual_seed(42)
    h_base = torch.randn((1, 16, 64), generator=gen, dtype=torch.float64)
    ref = compute_residual_geometry(h_base)
    _assert_json_finite(ref)

    invariant_keys = (
        "erank_all",
        "erank_non_bos",
        "anisotropy_top1_sv_ratio_all",
        "anisotropy_top1_sv_ratio_non_bos",
        "channel_kurtosis_all",
        "channel_kurtosis_non_bos",
    )
    for scale in (1e-8, 1e-4, 1e-3, 1.0, 1e40, 1e80, 1e160):
        res = compute_residual_geometry(h_base * scale)
        _assert_json_finite(res)
        for key in invariant_keys:
            assert res[key] == pytest.approx(ref[key], rel=1e-4), (
                f"Scale invariance failed for {key} at scale={scale}: "
                f"got {res[key]}, expected {ref[key]}"
            )


@pytest.mark.tier5
def test_value_transport_no_catastrophic_cancellation_extreme_v_sink() -> None:
    """Extreme collinear v_sink must not suffer catastrophic cancellation in other_out."""
    T, d_v = 6, 8
    attn = torch.zeros((1, 1, T, T), dtype=torch.float64)
    attn[0, 0, 0, 0] = 1.0
    for i in range(1, T):
        attn[0, 0, i, 0] = 0.5
        attn[0, 0, i, i] = 0.5

    for v0_scale in (1e4, 1e12, 1e16):
        v = torch.zeros((1, 1, T, d_v), dtype=torch.float64)
        v[0, 0, 0, 0] = v0_scale
        v[0, 0, 1:, 0] = 1.0
        res = compute_value_transport_metrics(attn, v, sink_idx=0)
        _assert_json_finite(res)
        expected = (0.5 * v0_scale) / (0.5 + 1e-8)
        assert res["sink_update_ratio"] == pytest.approx(expected, rel=1e-4), (
            f"Catastrophic cancellation at v0_scale={v0_scale}: "
            f"got {res['sink_update_ratio']}, expected {expected}"
        )


@pytest.mark.tier5
def test_spectral_alignment_small_skew_symmetric_and_d1_boundary() -> None:
    """Small skew-symmetric W_OV must not misroute to eigh; d=1 boundary must be exact."""
    gen = torch.Generator(device="cpu").manual_seed(7)
    h2 = torch.randn((1, 4, 2), generator=gen, dtype=torch.float64)
    for eps in (1e-4, 1e-8, 1e-9):
        w_skew = torch.tensor([[0.0, -eps], [eps, 0.0]], dtype=torch.float64)
        res = compute_value_spectral_alignment(h2, w_skew, bos_idx=0)
        _assert_json_finite(res)
        assert abs(res["v_lambda_max_real"]) < 1e-12
        assert abs(res["v_spectral_gap"]) < 1e-12

    h1 = torch.tensor([[[1.0], [2.0], [-3.0]]], dtype=torch.float64)
    w1 = torch.tensor([[3.0]], dtype=torch.float64)
    res1 = compute_value_spectral_alignment(h1, w1, bos_idx=0)
    _assert_json_finite(res1)
    assert res1["v_lambda_max_real"] == pytest.approx(3.0, abs=1e-12)
    assert res1["v_spectral_gap"] == pytest.approx(0.0, abs=1e-12)
    assert res1["non_bos_eigenvector_alignment"] == pytest.approx(1.0, abs=1e-12)


@pytest.mark.tier5
def test_metrics_nonfinite_nan_inf_inputs_graceful_finite_output() -> None:
    """All 4 metric functions must return finite JSON dicts on NaN/Inf inputs without crashing."""
    for bad_val in (float("nan"), float("inf")):
        attn = torch.full((1, 2, 4, 4), 0.25, dtype=torch.float64)
        attn[0, 0, 1, 0] = bad_val
        logits = torch.full((1, 2, 4, 4), float("-inf"), dtype=torch.float64)
        logits[0, 1, 2, 1] = bad_val
        values = torch.ones((1, 2, 4, 4), dtype=torch.float64)
        values[0, 0, 2, 0] = bad_val
        hidden = torch.ones((1, 4, 4), dtype=torch.float64)
        hidden[0, 1, 2] = bad_val
        w_ov = torch.eye(4, dtype=torch.float64)
        w_ov[0, 1] = bad_val

        for out in (
            compute_attention_metrics(attn, logits=logits),
            compute_value_transport_metrics(attn, values, sink_idx=0),
            compute_residual_geometry(hidden, bos_idx=0),
            compute_value_spectral_alignment(hidden, w_ov, bos_idx=0),
        ):
            _assert_json_finite(out)
            for k, v in out.items():
                assert isinstance(v, float) and math.isfinite(v), f"{k}={v} is not finite"


@pytest.mark.tier5
def test_metrics_degenerate_boundaries_antipodal_zero_negative_and_oob() -> None:
    """Verify zero/negative attention, thresholds, T=3 secondary sink, antipodal tokens, d=1, and OOB."""
    for bad_attn in (
        torch.zeros((1, 2, 4, 4), dtype=torch.float64),
        torch.full((1, 2, 4, 4), -0.5, dtype=torch.float64),
    ):
        res = compute_attention_metrics(bad_attn)
        _assert_json_finite(res)
        assert res["sink1_mean"] == pytest.approx(0.0, abs=1e-12)
        assert res["attn_entropy_mean"] == pytest.approx(0.0, abs=1e-12)

    # Pure BOS sink with extreme sink_threshold boundaries (0.0 and 1.0)
    pure_bos = torch.zeros((1, 2, 4, 4), dtype=torch.float64)
    pure_bos[:, :, :, 0] = 1.0
    res_t0 = compute_attention_metrics(pure_bos, sink_threshold=0.0)
    res_t1 = compute_attention_metrics(pure_bos, sink_threshold=1.0)
    assert res_t0["sink1_frac_heads"] == pytest.approx(1.0, abs=1e-12)
    assert res_t1["sink1_frac_heads"] == pytest.approx(0.0, abs=1e-12)

    # Minimal T=3 secondary sink: column j=1 gets 0.7 on queries i=1,2 -> exposure mean = 0.7
    sec_attn = torch.tensor(
        [[[[1.0, 0.0, 0.0], [0.3, 0.7, 0.0], [0.1, 0.7, 0.2]]]],
        dtype=torch.float64,
    )
    res_sec = compute_attention_metrics(sec_attn)
    assert res_sec["secondary_sink_max_non_bos"] == pytest.approx(0.7, abs=1e-12)

    # Exact antipodal non-BOS tokens + orthogonal BOS
    h_anti = torch.tensor([[[0.0, 1.0], [1.0, 0.0], [-1.0, 0.0]]], dtype=torch.float64)
    geom_anti = compute_residual_geometry(h_anti, bos_idx=0)
    assert geom_anti["cosine_non_bos_mean"] == pytest.approx(-1.0, abs=1e-12)
    assert geom_anti["erank_non_bos"] == pytest.approx(1.0, abs=1e-12)
    assert geom_anti["cosine_to_bos_mean"] == pytest.approx(0.0, abs=1e-12)

    # d=1 residual geometry -> channel_kurtosis_all == 0.0
    h_d1 = torch.tensor([[[1.0], [2.0], [3.0]]], dtype=torch.float64)
    geom_d1 = compute_residual_geometry(h_d1, bos_idx=0)
    assert geom_d1["channel_kurtosis_all"] == pytest.approx(0.0, abs=1e-12)

    # Out-of-bounds indices & mismatched logits shape raise ValueError
    vals = torch.ones((1, 1, 3, 2), dtype=torch.float64)
    w2 = torch.eye(2, dtype=torch.float64)
    for bad_idx in (-1, 3):
        with pytest.raises(ValueError):
            compute_value_transport_metrics(sec_attn, vals, sink_idx=bad_idx)
        with pytest.raises(ValueError):
            compute_residual_geometry(h_anti, bos_idx=bad_idx)
        with pytest.raises(ValueError):
            compute_value_spectral_alignment(h_anti, w2, bos_idx=bad_idx)

    with pytest.raises(ValueError):
        compute_attention_metrics(sec_attn, logits=torch.zeros((1, 1, 4, 4)))


@pytest.mark.tier5
def test_theory_sim_zero_steps_single_token_dim1_and_invalid_boundaries() -> None:
    """Verify steps=0, n_tokens=1, dim=1 exact drift, and invalid dt/beta rejections."""
    # steps=0
    res0 = run_sdpa_dynamics(SimConfig(n_tokens=6, dim=4, steps=0, dt=0.25, seed=1))
    _assert_json_finite(res0)
    assert len(res0["trajectory"]) == 1
    assert res0["final"] == res0["trajectory"][0]
    assert res0["final"]["t"] == pytest.approx(0.0, abs=1e-12)
    assert res0["final"]["token0_drift"] == pytest.approx(0.0, abs=1e-12)

    # n_tokens=1 (both NOP modes)
    for nop in (False, True):
        res1 = run_sdpa_dynamics(
            SimConfig(n_tokens=1, dim=4, steps=5, dt=0.2, nop_sink_zero_v0=nop, seed=2)
        )
        _assert_json_finite(res1)
        assert res1["final"]["sink1_mean"] == pytest.approx(1.0, abs=1e-12)
        assert res1["final"]["erank_all"] == pytest.approx(1.0, abs=1e-12)
        assert res1["final"]["erank_non_bos"] == pytest.approx(0.0, abs=1e-12)
        assert res1["final"]["token0_drift"] == pytest.approx(0.0, abs=1e-12)

    # dim=1 across all norm modes, plus exact linear drift in pre_ln with identity V
    for mode in ("sphere", "pre_ln", "post_ln", "none"):
        res_d1 = run_sdpa_dynamics(
            SimConfig(n_tokens=6, dim=1, steps=5, dt=0.3, norm_mode=mode, seed=3)
        )
        _assert_json_finite(res_d1)
        if mode == "pre_ln":
            assert res_d1["final"]["token0_drift"] == pytest.approx(5 * 0.3, rel=1e-6)

    # Invalid dt / beta configs raise ValueError
    for bad_kwargs in (
        {"dt": 0.0},
        {"dt": -0.1},
        {"dt": float("inf")},
        {"dt": float("nan")},
        {"beta": float("inf")},
        {"beta": float("-inf")},
        {"beta": float("nan")},
    ):
        with pytest.raises(ValueError):
            SimConfig(**bad_kwargs)


@pytest.mark.tier5
def test_theory_sim_negative_beta_and_extreme_dt_overflow_guard() -> None:
    """Negative beta stays finite with causal anchoring; extreme dt overflow never crashes or emits Inf."""
    for beta in (-5.0, -1000.0):
        for causal in (True, False):
            for vmode in ("identity", "symmetric_neg"):
                res = run_sdpa_dynamics(
                    SimConfig(
                        n_tokens=8,
                        dim=4,
                        steps=10,
                        dt=0.2,
                        beta=beta,
                        causal=causal,
                        value_mode=vmode,
                        seed=11,
                    )
                )
                _assert_json_finite(res)
                if vmode == "identity" and causal:
                    assert res["final"]["token0_drift"] == pytest.approx(0.0, abs=1e-12)
                if vmode == "identity" and not causal:
                    assert res["final"]["token0_drift"] > 0.1

    # Extreme overflow stress: must not raise _LinAlgError or emit non-finite JSON
    res_pre = run_sdpa_dynamics(
        SimConfig(n_tokens=6, dim=4, steps=3, dt=1e300, norm_mode="pre_ln", seed=5)
    )
    _assert_json_finite(res_pre)

    res_none = run_sdpa_dynamics(
        SimConfig(n_tokens=6, dim=4, steps=200, dt=10.0, norm_mode="none", seed=6)
    )
    _assert_json_finite(res_none)


# ===========================================================================
# Part 2: models.py, optimizers.py, probe_hf.py Adversarial Tests (7 tests)
# ===========================================================================


@pytest.mark.tier5
def test_tiny_transformer_seq_len_bounds_and_config_validation() -> None:
    """Validate seq_len bounds (0 and >max_seq_len), ndim!=2, set_beta_scale, and config fields."""
    for use_rope in (True, False):
        cfg = TinyTransformerConfig(
            vocab_size=32,
            max_seq_len=8,
            n_layers=2,
            d_model=16,
            n_heads=2,
            use_rope=use_rope,
        )
        model = TinyCausalTransformer(cfg)

        # seq_len > max_seq_len
        with pytest.raises(ValueError):
            model(torch.randint(0, 32, (1, 9)))
        # seq_len == 0
        with pytest.raises(ValueError):
            model(torch.empty((1, 0), dtype=torch.long))
        # input_ids.ndim != 2 (1D and 3D)
        with pytest.raises(ValueError):
            model(torch.randint(0, 32, (4,)))
        with pytest.raises(ValueError):
            model(torch.randint(0, 32, (1, 2, 4)))

    # set_beta_scale rejects negative, NaN, Inf
    model = TinyCausalTransformer(
        TinyTransformerConfig(vocab_size=32, max_seq_len=8, n_layers=1, d_model=16, n_heads=2)
    )
    for bad_beta in (-0.1, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            model.set_beta_scale(bad_beta)

    # Config rejects mlp_ratio <= 0, norm_eps <= 0 / non-finite, rope_theta <= 0 / non-finite
    for bad_cfg in (
        {"mlp_ratio": 0},
        {"mlp_ratio": -2},
        {"norm_eps": 0.0},
        {"norm_eps": -1e-5},
        {"norm_eps": float("nan")},
        {"norm_eps": float("inf")},
        {"rope_theta": 0.0},
        {"rope_theta": -100.0},
        {"rope_theta": float("nan")},
        {"rope_theta": float("inf")},
    ):
        with pytest.raises(ValueError):
            TinyTransformerConfig(vocab_size=32, max_seq_len=8, n_layers=1, d_model=16, n_heads=2, **bad_cfg)


@pytest.mark.tier5
def test_tiny_transformer_beta_zero_exact_causal_uniform_and_qk_norm_zero_grads() -> None:
    """beta_scale=0 yields exact 1/(i+1) causal-uniform attention and finite grads; zero Q/K weights stay finite."""
    torch.manual_seed(17)
    cfg = TinyTransformerConfig(
        vocab_size=32,
        max_seq_len=16,
        n_layers=2,
        d_model=16,
        n_heads=2,
        norm_type="pre_rmsnorm",
        qk_norm=True,
        beta_scale=0.0,
    )
    model = TinyCausalTransformer(cfg)
    x = torch.randint(0, 32, (2, 6))
    logits, diag = model(x, return_diagnostics=True)
    assert torch.isfinite(logits).all()

    T = x.shape[1]
    expected_attn = torch.zeros((T, T), dtype=torch.float32)
    for i in range(T):
        expected_attn[i, : i + 1] = 1.0 / (i + 1)
    for layer_attn in diag["attentions"]:
        assert torch.allclose(layer_attn, expected_attn.view(1, 1, T, T).expand_as(layer_attn), atol=1e-6)

    loss = logits.pow(2).mean()
    loss.backward()
    for name, p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Non-finite grad on {name}"
        if name.endswith("attn.w_q.weight") or name.endswith("attn.w_k.weight"):
            assert torch.allclose(p.grad, torch.zeros_like(p.grad), atol=1e-12)

    # Zeroed w_q and w_k with qk_norm=True and beta_scale=1.0
    model.zero_grad()
    model.set_beta_scale(1.0)
    with torch.no_grad():
        for block in model.blocks:
            block.attn.w_q.weight.zero_()
            block.attn.w_k.weight.zero_()
    logits2 = model(x)
    assert torch.isfinite(logits2).all()
    logits2.pow(2).mean().backward()
    for name, p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Zero-QK grad failed on {name}"


@pytest.mark.tier5
def test_muon_zero_grad_aspect_ratio_nd_rejection_and_ns_steps() -> None:
    """Verify Muon zero-grad WD, tall/wide sqrt(2) aspect ratio, 1D/3D handling, and NS step/Inf guards."""
    # 1. Zero-grad exact decoupled weight decay
    torch.manual_seed(21)
    p0 = nn.Parameter(torch.randn(8, 8))
    p_init = p0.detach().clone()
    lr, wd = 0.05, 0.2
    opt = Muon([{"params": [p0], "use_muon": True, "lr": lr, "weight_decay": wd}])
    p0.grad = torch.zeros_like(p0)
    opt.step()
    assert torch.isfinite(p0).all()
    assert torch.allclose(p0.detach(), p_init * (1.0 - lr * wd), atol=1e-6)

    # 2. Tall (32, 16) vs wide (16, 32) transposed gradients -> step norm ratio == sqrt(2)
    g_tall = torch.randn(32, 16)
    p_tall = nn.Parameter(torch.zeros(32, 16))
    p_wide = nn.Parameter(torch.zeros(16, 32))
    opt_aspect = Muon(
        [{"params": [p_tall, p_wide], "use_muon": True, "lr": 0.1, "weight_decay": 0.0}]
    )
    p_tall.grad = g_tall.clone()
    p_wide.grad = g_tall.T.clone()
    opt_aspect.step()
    ratio = p_tall.detach().norm().item() / p_wide.detach().norm().item()
    assert ratio == pytest.approx(math.sqrt(2.0), rel=1e-5)

    # 3. 1D and 3D parameters in use_muon=True raise ValueError
    for bad_shape in ((8,), (4, 4, 3)):
        p_bad = nn.Parameter(torch.randn(*bad_shape))
        opt_bad = Muon([{"params": [p_bad], "use_muon": True, "lr": 1e-2}])
        p_bad.grad = torch.randn_like(p_bad)
        with pytest.raises(ValueError):
            opt_bad.step()

    # build_optimizer safely routes 3D Conv1d weights to AdamW fallback
    mixed = nn.Sequential(nn.Conv1d(4, 4, kernel_size=3), nn.Flatten(), nn.Linear(12, 4))
    opt_mixed = build_optimizer(mixed, "muon", lr=1e-2, weight_decay=0.01)
    x_conv = torch.randn(2, 4, 5)
    mixed(x_conv).sum().backward()
    opt_mixed.step()
    for p in mixed.parameters():
        assert torch.isfinite(p).all()

    # 4. zeropower_via_newtonschulz5 rejects steps <= 0 and Inf; Muon rejects ns_steps < 1
    g_ok = torch.randn(8, 8)
    for bad_steps in (0, -1):
        with pytest.raises(ValueError):
            zeropower_via_newtonschulz5(g_ok, steps=bad_steps)
        with pytest.raises(ValueError):
            Muon([{"params": [nn.Parameter(torch.randn(4, 4))], "use_muon": True}], ns_steps=bad_steps)

    g_inf = torch.randn(8, 8)
    g_inf[0, 0] = float("inf")
    with pytest.raises(ValueError):
        zeropower_via_newtonschulz5(g_inf, steps=5)


@pytest.mark.tier5
def test_adamh_zero_norm_small_norm_lr0_radial_grad_and_extreme_wd() -> None:
    """Verify AdamH on zero-norm, small-norm lr=0/lr>0 sphere invariance, radial grad, and extreme WD."""
    # 1. Zero-norm parameter steps cleanly without NaN
    p_zero = nn.Parameter(torch.zeros(4, 4))
    opt_z = AdamH([{"params": [p_zero], "use_hyperball": True, "lr": 0.05}])
    p_zero.grad = torch.ones(4, 4)
    opt_z.step()
    assert torch.isfinite(p_zero).all()

    # 2. Small-norm parameter (r0 = 1e-6) preserves exact radius at lr=0.0 and lr=0.05
    torch.manual_seed(31)
    base = torch.randn(4, 4)
    base = base / base.norm() * 1e-6
    p_lr0 = nn.Parameter(base.clone())
    opt_lr0 = AdamH([{"params": [p_lr0], "use_hyperball": True, "lr": 0.0, "eps": 1e-8}])
    for _ in range(10):
        p_lr0.grad = torch.randn(4, 4)
        opt_lr0.step()
    assert torch.allclose(p_lr0.detach(), base, atol=0.0, rtol=0.0)

    p_small = nn.Parameter(base.clone())
    opt_small = AdamH([{"params": [p_small], "use_hyperball": True, "lr": 0.05, "eps": 1e-8}])
    for _ in range(5):
        p_small.grad = torch.randn(4, 4)
        opt_small.step()
    assert p_small.detach().norm().item() == pytest.approx(1e-6, rel=1e-5)

    # 3. Purely radial Adam direction (u_tan == 0) stays finite on exact sphere
    p_rad = nn.Parameter(torch.ones(4, 4))
    r0_rad = p_rad.detach().norm().item()
    opt_rad = AdamH([{"params": [p_rad], "use_hyperball": True, "lr": 0.1}])
    p_rad.grad = torch.ones(4, 4)
    opt_rad.step()
    assert torch.isfinite(p_rad).all()
    assert p_rad.detach().norm().item() == pytest.approx(r0_rad, rel=1e-5)

    # 4. Extreme weight_decay=100.0 is forced to 0.0 on hyperball group and preserves radius
    p_wd = nn.Parameter(torch.randn(8, 8))
    r0_wd = p_wd.detach().norm().item()
    opt_wd = AdamH([{"params": [p_wd], "use_hyperball": True, "lr": 0.05, "weight_decay": 100.0}])
    assert opt_wd.param_groups[0]["weight_decay"] == 0.0
    for _ in range(5):
        p_wd.grad = torch.randn(8, 8)
        opt_wd.step()
    assert p_wd.detach().norm().item() == pytest.approx(r0_wd, rel=1e-5)


@pytest.mark.tier5
def test_probe_loaded_model_exception_cleanup_and_state_restoration() -> None:
    """Exception mid-forward must clean up ALL_ATTENTION_FUNCTIONS and restore _attn_implementation and model.training."""
    model = _make_tiny_gpt2()
    tokenizer = _EmptyCapableTokenizer()
    model.train()
    model.config._attn_implementation = "sdpa"

    def _fail_hook(_module: nn.Module, _inp: Any, _out: Any) -> None:
        raise RuntimeError("injected_probe_failure")

    handle = model.transformer.h[1].register_forward_hook(_fail_hook)
    try:
        with pytest.raises(RuntimeError, match="injected_probe_failure"):
            probe_loaded_model(model, tokenizer, ["hello world"], max_length=16)
    finally:
        handle.remove()

    leaked = [k for k in ALL_ATTENTION_FUNCTIONS if k.startswith("sdpa_dynamics_probe_")]
    assert leaked == [], f"Leaked probe keys in ALL_ATTENTION_FUNCTIONS: {leaked}"
    assert model.config._attn_implementation == "sdpa"
    assert model.training is True

    # Normal execution must also restore training mode and _attn_implementation
    res = probe_loaded_model(model, tokenizer, ["hello world"], max_length=16)
    _assert_json_finite(res)
    leaked_after = [k for k in ALL_ATTENTION_FUNCTIONS if k.startswith("sdpa_dynamics_probe_")]
    assert leaked_after == []
    assert model.config._attn_implementation == "sdpa"
    assert model.training is True


@pytest.mark.tier5
def test_probe_loaded_model_beta_zero_and_ablate_bos_exact_identities() -> None:
    """beta_multiplier=0.0 (alone and with ablate_bos=True) must satisfy exact causal-uniform identities."""
    model = _make_tiny_gpt2()
    tokenizer = _EmptyCapableTokenizer(bos_token_id=1, eos_token_id=2)
    prompt = "abcdefg"  # 7 chars + 1 BOS = T=8
    T = 8

    # 1. beta_multiplier=0.0, ablate_bos=False
    res0 = probe_loaded_model(
        model,
        tokenizer,
        [prompt],
        max_length=16,
        beta_multiplier=0.0,
        ablate_bos=False,
        prepend_bos=True,
    )
    _assert_json_finite(res0)
    exp_entropy = sum(math.log(i + 1) for i in range(T)) / T
    exp_ipr = sum(1.0 / (i + 1) for i in range(T)) / T
    for layer in res0["layers"]:
        assert layer["attn_entropy_mean"] == pytest.approx(exp_entropy, abs=1e-5)
        assert layer["attn_ipr_mean"] == pytest.approx(exp_ipr, abs=1e-5)
        assert layer["sink1_mean"] == pytest.approx(exp_ipr, abs=1e-5)
        assert layer["logit_spread_allrows"] == pytest.approx(0.0, abs=1e-5)

    # 2. beta_multiplier=0.0, ablate_bos=True
    res_ab = probe_loaded_model(
        model,
        tokenizer,
        [prompt],
        max_length=16,
        beta_multiplier=0.0,
        ablate_bos=True,
        prepend_bos=True,
    )
    _assert_json_finite(res_ab)
    exp_entropy_ab = sum(math.log(i) for i in range(1, T)) / T
    exp_sink1_ab = 1.0 / T
    for layer in res_ab["layers"]:
        assert layer["sink1_mean"] == pytest.approx(exp_sink1_ab, abs=1e-5)
        assert layer["attn_entropy_mean"] == pytest.approx(exp_entropy_ab, abs=1e-5)


@pytest.mark.tier5
def test_probe_loaded_model_empty_and_single_token_prompts() -> None:
    """Empty (including float32) and 1-token prompts must probe cleanly across GPT-2 and Llama."""
    models = (_make_tiny_gpt2(), _make_tiny_llama())
    for model in models:
        for empty_dtype in (torch.long, torch.float32):
            tok = _EmptyCapableTokenizer(bos_token_id=1, eos_token_id=2, empty_dtype=empty_dtype)
            for prepend_bos in (True, False):
                for ablate_bos in (True, False):
                    res = probe_loaded_model(
                        model,
                        tok,
                        [""],
                        max_length=8,
                        ablate_bos=ablate_bos,
                        prepend_bos=prepend_bos,
                    )
                    _assert_json_finite(res)
                    for layer in res["layers"]:
                        assert layer["sink1_mean"] == pytest.approx(1.0, abs=1e-6)
                        assert layer["attn_entropy_mean"] == pytest.approx(0.0, abs=1e-6)

        tok_f32 = _EmptyCapableTokenizer(bos_token_id=1, eos_token_id=2, empty_dtype=torch.float32)
        res_len1 = probe_loaded_model(
            model, tok_f32, ["Hello world!"], max_length=1, ablate_bos=True, prepend_bos=True
        )
        _assert_json_finite(res_len1)
        for layer in res_len1["layers"]:
            assert layer["sink1_mean"] == pytest.approx(1.0, abs=1e-6)
            assert layer["attn_entropy_mean"] == pytest.approx(0.0, abs=1e-6)

        res_mixed = probe_loaded_model(
            model, tok_f32, ["", "Hello world!"], max_length=16, ablate_bos=False, prepend_bos=True
        )
        _assert_json_finite(res_mixed)
        assert res_mixed["n_prompts"] == 2
