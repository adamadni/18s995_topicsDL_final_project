"""Unit tests for sdpa_dynamics.models (Feature F7)."""

from __future__ import annotations

import pytest
import torch

from sdpa_dynamics.metrics import (
    compute_attention_metrics,
    compute_residual_geometry,
    compute_value_spectral_alignment,
    compute_value_transport_metrics,
)
from sdpa_dynamics.models import (
    VALID_NORM_TYPES,
    TinyCausalTransformer,
    TinyTransformerConfig,
)


@pytest.mark.parametrize("norm_type", VALID_NORM_TYPES)
@pytest.mark.parametrize("qk_norm", [False, True])
@pytest.mark.parametrize("use_rope", [False, True])
def test_all_norm_qk_rope_combinations(
    norm_type: str, qk_norm: bool, use_rope: bool
) -> None:
    torch.manual_seed(0)
    cfg = TinyTransformerConfig(
        vocab_size=64,
        max_seq_len=32,
        n_layers=2,
        d_model=32,
        n_heads=4,
        norm_type=norm_type,
        qk_norm=qk_norm,
        use_rope=use_rope,
    )
    model = TinyCausalTransformer(cfg)
    x = torch.randint(0, cfg.vocab_size, (2, 12))
    logits = model(x)
    assert logits.shape == (2, 12, cfg.vocab_size)
    assert torch.isfinite(logits).all()

    loss = logits.pow(2).mean()
    loss.backward()
    for name, p in model.named_parameters():
        assert p.grad is not None, f"Missing grad for {name}"
        assert torch.isfinite(p.grad).all(), f"Non-finite grad for {name}"


def test_causal_masking_strict_invariance() -> None:
    torch.manual_seed(1)
    cfg = TinyTransformerConfig(vocab_size=64, max_seq_len=32, n_layers=2, d_model=32, n_heads=4)
    model = TinyCausalTransformer(cfg).eval()
    x1 = torch.randint(0, 64, (2, 10))
    x2 = x1.clone()
    x2[:, 5:] = (x2[:, 5:] + 7) % 64

    with torch.no_grad():
        y1 = model(x1)
        y2 = model(x2)
    assert torch.allclose(y1[:, :5, :], y2[:, :5, :], atol=1e-5)


def test_beta_scale_exact_logit_scaling() -> None:
    torch.manual_seed(2)
    cfg = TinyTransformerConfig(vocab_size=64, max_seq_len=32, n_layers=2, d_model=32, n_heads=4)
    model = TinyCausalTransformer(cfg).eval()
    x = torch.randint(0, 64, (1, 10))

    with torch.no_grad():
        _, d1 = model(x, return_diagnostics=True)
        model.set_beta_scale(2.5)
        _, d2 = model(x, return_diagnostics=True)

    l1 = d1["logits"][0]
    l2 = d2["logits"][0]
    finite = torch.isfinite(l1)
    assert torch.allclose(l2[finite], 2.5 * l1[finite], atol=1e-5)

    m1 = compute_attention_metrics(d1["attentions"][0], logits=l1)
    m2 = compute_attention_metrics(d2["attentions"][0], logits=l2)
    assert m2["attn_entropy_mean"] < m1["attn_entropy_mean"]


def test_qk_norm_scale_invariance() -> None:
    torch.manual_seed(3)
    x = torch.randint(0, 64, (1, 8))

    # With QK-Norm: scaling w_q weight by 10 leaves layer-0 logits invariant
    cfg_qn = TinyTransformerConfig(
        vocab_size=64,
        max_seq_len=32,
        n_layers=1,
        d_model=32,
        n_heads=4,
        qk_norm=True,
        norm_eps=1e-12,
    )
    m_qn = TinyCausalTransformer(cfg_qn).eval()
    with torch.no_grad():
        _, d_before = m_qn(x, return_diagnostics=True)
        m_qn.blocks[0].attn.w_q.weight.mul_(10.0)
        _, d_after = m_qn(x, return_diagnostics=True)
    l_before = d_before["logits"][0]
    l_after = d_after["logits"][0]
    fin = torch.isfinite(l_before)
    assert torch.allclose(l_after[fin], l_before[fin], atol=1e-5)

    # Without QK-Norm: scaling w_q weight by 10 scales layer-0 logits by 10
    cfg_no = TinyTransformerConfig(
        vocab_size=64, max_seq_len=32, n_layers=1, d_model=32, n_heads=4, qk_norm=False
    )
    m_no = TinyCausalTransformer(cfg_no).eval()
    with torch.no_grad():
        _, d_b = m_no(x, return_diagnostics=True)
        m_no.blocks[0].attn.w_q.weight.mul_(10.0)
        _, d_a = m_no(x, return_diagnostics=True)
    lb = d_b["logits"][0]
    la = d_a["logits"][0]
    fin2 = torch.isfinite(lb)
    assert torch.allclose(la[fin2], 10.0 * lb[fin2], atol=1e-4)


def test_diagnostics_contract_and_metrics_integration() -> None:
    torch.manual_seed(4)
    cfg = TinyTransformerConfig(vocab_size=64, max_seq_len=32, n_layers=3, d_model=32, n_heads=4)
    model = TinyCausalTransformer(cfg).eval()
    x = torch.randint(0, 64, (2, 10))

    with torch.no_grad():
        logits, diag = model(x, return_diagnostics=True)

    assert logits.shape == (2, 10, 64)
    assert len(diag["attentions"]) == 3
    assert len(diag["logits"]) == 3
    assert len(diag["values"]) == 3
    assert len(diag["w_ov"]) == 3
    assert len(diag["hidden_states"]) == 4

    upper = torch.triu(torch.ones((10, 10), dtype=torch.bool), diagonal=1)
    for l_idx in range(3):
        a = diag["attentions"][l_idx]
        lg = diag["logits"][l_idx]
        v = diag["values"][l_idx]
        h = diag["hidden_states"][l_idx + 1]
        w_ov = diag["w_ov"][l_idx]

        assert a.shape == (2, 4, 10, 10)
        assert v.shape == (2, 4, 10, 8)
        assert h.shape == (2, 10, 32)
        assert w_ov.shape == (32, 32)
        assert torch.allclose(a.sum(dim=-1), torch.ones((2, 4, 10)), atol=1e-5)
        assert (a[:, :, upper] == 0.0).all()
        assert torch.isneginf(lg[:, :, upper]).all()

        # Run all 4 metrics functions
        compute_attention_metrics(a, logits=lg)
        compute_value_transport_metrics(a, v, sink_idx=0)
        compute_residual_geometry(h, bos_idx=0)
        compute_value_spectral_alignment(h, w_ov, bos_idx=0)


def test_invalid_config_raises() -> None:
    with pytest.raises(ValueError):
        TinyTransformerConfig(norm_type="invalid")
    with pytest.raises(ValueError):
        TinyTransformerConfig(d_model=30, n_heads=4)
    # beta_scale == 0.0 is valid (uniform causal attention limit)
    cfg_zero = TinyTransformerConfig(beta_scale=0.0)
    assert cfg_zero.beta_scale == 0.0
    for bad_beta in (-1.0, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            TinyTransformerConfig(beta_scale=bad_beta)
