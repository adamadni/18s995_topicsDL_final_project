"""Unit tests for interventions I1–I6, ablations B1–B5, row-0 invariance, and E4 mechanical null."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from transformers import GPTNeoXConfig, GPTNeoXForCausalLM, LlamaConfig, LlamaForCausalLM

from sdpa_dynamics.data import PreparedInputs
from sdpa_dynamics.metrics import compute_ov_value_ratio
from sdpa_dynamics.probe_hf import HFProbeHarness, ProbeIntervention, calibrate_i6_control, extract_w_o_grams
from sdpa_dynamics.stats import check_h1b_i6_same_change


def _tiny_neox(seed: int = 42) -> GPTNeoXForCausalLM:
    torch.manual_seed(seed)
    cfg = GPTNeoXConfig(
        vocab_size=128,
        max_position_embeddings=256,
        hidden_size=48,
        num_hidden_layers=3,
        num_attention_heads=4,
        intermediate_size=96,
        attn_implementation="eager",
    )
    return GPTNeoXForCausalLM(cfg).eval()


def _tiny_llama(seed: int = 42) -> LlamaForCausalLM:
    torch.manual_seed(seed)
    cfg = LlamaConfig(
        vocab_size=128,
        max_position_embeddings=256,
        hidden_size=48,
        num_hidden_layers=3,
        num_attention_heads=6,
        num_key_value_heads=2,
        intermediate_size=96,
        attn_implementation="eager",
    )
    return LlamaForCausalLM(cfg).eval()


def _make_arch_model(arch: str, seed: int = 42):
    if arch == "gpt_neox":
        return _tiny_neox(seed)
    if arch == "llama":
        return _tiny_llama(seed)
    raise ValueError(arch)


def _prep(seq_len: int = 160, n_docs: int = 2, seed: int = 7) -> PreparedInputs:
    rng = np.random.default_rng(seed)
    ids = rng.integers(5, 120, size=(n_docs, seq_len), dtype=np.int64)
    ids[:, 0] = 0
    return PreparedInputs(
        input_ids=torch.from_numpy(ids),
        first_token_condition="BOS",
        first_token_ids=[0] * n_docs,
        probe_start=seq_len - 128,
        probe_end=seq_len,
        probe_len=128,
        doc_ids=[f"d{i}" for i in range(n_docs)],
        source_lines=list(range(n_docs)),
        domain="natural",
    )


def test_e4_layer0_mechanical_null_exact_identity() -> None:
    """E4 D4 required unit test: on layer 0 under B1, observed == offline mechanical null to < 1e-6."""
    m = _tiny_neox()
    p = _prep(seq_len=160, n_docs=2)
    h = HFProbeHarness(m, device="cpu")

    base = h.run_pass(
        p,
        ProbeIntervention(mode="none"),
        collect_attn_stats=True,
        compute_c_curve=False,
        compute_ov_ratios=False,
        compute_mechanical_null=True,
        capture_probe_residuals=False,
    )
    fixed_cols = [l["top5_cols"] for l in base["attn_stats"]]
    b1 = h.run_pass(
        p,
        ProbeIntervention(mode="B1", c=1.0),
        collect_attn_stats=True,
        compute_c_curve=False,
        compute_ov_ratios=False,
        fixed_secondary_cols_per_layer=fixed_cols,
        capture_probe_residuals=False,
    )
    # Layer 0 receives identical inputs in base and B1 -> observed MUST equal mechanical null
    np.testing.assert_allclose(
        b1["attn_stats"][0]["concentration_index"],
        base["mechanical_null"][0]["concentration_index"],
        atol=1e-6,
        rtol=1e-5,
    )
    np.testing.assert_allclose(
        b1["attn_stats"][0]["secondary_sink_mass"],
        base["mechanical_null"][0]["secondary_sink_mass"],
        atol=1e-6,
        rtol=1e-5,
    )


@pytest.mark.parametrize("arch", ("gpt_neox", "llama"))
@pytest.mark.parametrize("mode", ("B1", "B2", "B3", "B4", "I3", "I4", "I5", "I6_noise"))
def test_row0_never_edited_across_all_interventions_and_ablations(arch: str, mode: str) -> None:
    """Audit #7: position 0 residual output at every layer must be unchanged on both MHA & GQA."""
    m = _make_arch_model(arch)
    p = _prep(seq_len=160, n_docs=1)
    h = HFProbeHarness(m, device="cpu")

    base = h.run_pass(
        p, ProbeIntervention(mode="none"),
        collect_attn_stats=False, compute_ov_ratios=False,
        capture_probe_residuals=True, capture_all_layer_residuals=True,
    )
    kwargs = {"mode": mode, "c": 2.0 if mode in ("I3", "I4", "I5") else 1.0}
    if mode == "I6_noise":
        kwargs["noise_sigma"] = 0.5
        kwargs["c"] = 1.0
    alt = h.run_pass(
        p, ProbeIntervention(**kwargs),
        collect_attn_stats=False, compute_ov_ratios=False,
        capture_probe_residuals=True, capture_all_layer_residuals=True,
    )
    for l_idx in range(h.n_layers):
        np.testing.assert_allclose(
            alt["pos0_residuals"][l_idx],
            base["pos0_residuals"][l_idx],
            atol=1e-5,
            rtol=1e-5,
        )


@pytest.mark.parametrize("arch", ("gpt_neox", "llama"))
def test_i5_target_shuffle_conservation_audit8(arch: str) -> None:
    """Audit #8: I5 must preserve row sums, col-0 sink weight, zero future weights, and sorted content weights."""
    m = _make_arch_model(arch)
    p = _prep(seq_len=160, n_docs=1)
    h = HFProbeHarness(m, device="cpu")

    base = h.run_pass(
        p, ProbeIntervention(mode="none", c=1.0),
        collect_attn_stats=False, compute_ov_ratios=False, capture_probe_residuals=False,
        capture_layer0_debug=True,
    )
    shuf = h.run_pass(
        p, ProbeIntervention(mode="I5", c=1.0, seed=99),
        collect_attn_stats=False, compute_ov_ratios=False, capture_probe_residuals=False,
        capture_layer0_debug=True,
    )
    a_base = base["layer0_debug"]["attn_weights"]  # (1, H, T, T)
    a_shuf = shuf["layer0_debug"]["attn_weights"]

    # Rows < 16 untouched
    assert torch.equal(a_shuf[:, :, :16, :], a_base[:, :, :16, :])

    changed_any = False
    for h_i in range(a_base.shape[1]):
        for row_i in range(16, a_base.shape[2]):
            assert float(a_shuf[0, h_i, row_i].sum()) == pytest.approx(1.0, abs=1e-6)
            assert float(a_shuf[0, h_i, row_i, 0]) == float(a_base[0, h_i, row_i, 0])
            if row_i + 1 < a_base.shape[2]:
                assert float(a_shuf[0, h_i, row_i, row_i + 1 :].abs().max()) == 0.0
            c_base = torch.sort(a_base[0, h_i, row_i, 1 : row_i + 1]).values
            c_shuf = torch.sort(a_shuf[0, h_i, row_i, 1 : row_i + 1]).values
            assert torch.equal(c_base, c_shuf)
            if not torch.equal(a_base[0, h_i, row_i, 1 : row_i + 1], a_shuf[0, h_i, row_i, 1 : row_i + 1]):
                changed_any = True
    assert changed_any, "I5 shuffle did not permute any content weights!"


@pytest.mark.parametrize("arch", ("gpt_neox", "llama"))
@pytest.mark.parametrize("mode", ("I3", "I4"))
def test_i3_i4_identity_at_c1_audit9(arch: str, mode: str) -> None:
    """Audit #9: at c=1, layer-0 attention matches baseline < 1e-6 and end-to-end probe loss < 1e-3 nats."""
    m = _make_arch_model(arch)
    p = _prep(seq_len=160, n_docs=2)
    h = HFProbeHarness(m, device="cpu")

    base = h.run_pass(
        p, ProbeIntervention(mode="none", c=1.0),
        collect_attn_stats=False, compute_ov_ratios=False, capture_probe_residuals=False,
        capture_layer0_debug=True,
    )
    alt = h.run_pass(
        p, ProbeIntervention(mode=mode, c=1.0),
        collect_attn_stats=False, compute_ov_ratios=False, capture_probe_residuals=False,
        capture_layer0_debug=True,
    )
    diff_l0 = float(torch.max(torch.abs(alt["layer0_debug"]["attn_weights"] - base["layer0_debug"]["attn_weights"])).item())
    assert diff_l0 < 1e-6
    assert abs(alt["probe_loss_mean"] - base["probe_loss_mean"]) < 1e-3


def test_b3_causal_mean_value_sink_exact_layer0_value() -> None:
    """Exact B3 check: layer 0 replaces v_0 with causal running mean_{1<=k<=i} v_k on rows i>=1, leaving row 0 untouched."""
    m = _tiny_neox(seed=17)
    p = _prep(seq_len=160, n_docs=1)
    h = HFProbeHarness(m, device="cpu")

    ln_out_list: list[torch.Tensor] = []
    dense_in_none: list[torch.Tensor] = []
    dense_in_b3: list[torch.Tensor] = []

    def _cap_ln(_mod, _inp, output):
        ln_out_list.append(output.detach().clone())

    def _cap_dense_pre(bucket: list[torch.Tensor]):
        def _hook(_mod, inp):
            bucket.append(inp[0].detach().clone())
        return _hook

    h_ln = m.gpt_neox.layers[0].input_layernorm.register_forward_hook(_cap_ln)
    h_d0 = m.gpt_neox.layers[0].attention.dense.register_forward_pre_hook(_cap_dense_pre(dense_in_none))
    try:
        base = h.run_pass(
            p, ProbeIntervention(mode="none", c=1.0),
            collect_attn_stats=False, compute_ov_ratios=False, capture_probe_residuals=False,
            capture_layer0_debug=True,
        )
    finally:
        h_ln.remove()
        h_d0.remove()

    h_d3 = m.gpt_neox.layers[0].attention.dense.register_forward_pre_hook(_cap_dense_pre(dense_in_b3))
    try:
        h.run_pass(
            p, ProbeIntervention(mode="B3", c=1.0),
            collect_attn_stats=False, compute_ov_ratios=False, capture_probe_residuals=False,
        )
    finally:
        h_d3.remove()

    attn0 = base["layer0_debug"]["attn_weights"]  # (1, H, T, T)
    B, H, T, _ = attn0.shape
    d_h = m.config.hidden_size // H
    qkv = m.gpt_neox.layers[0].attention.query_key_value(ln_out_list[0])  # (1, T, 3*d)
    v = qkv.view(B, T, H, 3 * d_h).chunk(3, dim=-1)[2].permute(0, 2, 1, 3)  # (1, H, T, d_h)

    # Confirm extracted v matches dense_in_none identically before checking B3 formula
    expected_none = torch.matmul(attn0, v).transpose(1, 2).contiguous().view(B, T, H * d_h)
    torch.testing.assert_close(dense_in_none[0], expected_none, atol=1e-5, rtol=1e-5)

    counts = torch.arange(1, T, dtype=v.dtype).view(1, 1, -1, 1)
    causal_mean_v = torch.cumsum(v[:, :, 1:, :], dim=2) / counts
    delta_v = causal_mean_v - v[:, :, 0:1, :]
    expected_b3 = torch.matmul(attn0, v).clone()
    expected_b3[:, :, 1:, :] += attn0[:, :, 1:, 0:1] * delta_v
    expected_b3_flat = expected_b3.transpose(1, 2).contiguous().view(B, T, H * d_h)

    torch.testing.assert_close(dense_in_b3[0], expected_b3_flat, atol=1e-5, rtol=1e-5)
    # Row 0 untouched!
    torch.testing.assert_close(dense_in_b3[0][:, 0, :], dense_in_none[0][:, 0, :], atol=1e-6, rtol=1e-6)


def test_b4_attraction_sink_exact_layer0_value() -> None:
    """Exact B4 check: layer 0 attention output replaces o_0 contribution on rows i>=1 with sum_h A_{i,0} med_ov^(h) x0_unit."""
    m = _tiny_neox(seed=23)
    p = _prep(seq_len=160, n_docs=1)
    h = HFProbeHarness(m, device="cpu")

    block_x0: list[torch.Tensor] = []
    ln_out_list: list[torch.Tensor] = []
    attn_out_b2: list[torch.Tensor] = []
    attn_out_b4: list[torch.Tensor] = []

    def _cap_x0(_mod, inp):
        block_x0.append(inp[0][:, 0, :].detach().clone())

    def _cap_ln(_mod, _inp, output):
        ln_out_list.append(output.detach().clone())

    def _cap_attn_out(bucket: list[torch.Tensor]):
        def _hook(_mod, _inp, out):
            t = out[0] if isinstance(out, tuple) else out
            bucket.append(t.detach().clone())
        return _hook

    h_x0 = m.gpt_neox.layers[0].register_forward_pre_hook(_cap_x0)
    h_ln = m.gpt_neox.layers[0].input_layernorm.register_forward_hook(_cap_ln)
    h_o2 = m.gpt_neox.layers[0].attention.register_forward_hook(_cap_attn_out(attn_out_b2))
    try:
        h.run_pass(
            p, ProbeIntervention(mode="B2", c=1.0),
            collect_attn_stats=False, compute_ov_ratios=False, capture_probe_residuals=False,
            capture_layer0_debug=True,
        )
    finally:
        h_x0.remove()
        h_ln.remove()
        h_o2.remove()

    h_o4 = m.gpt_neox.layers[0].attention.register_forward_hook(_cap_attn_out(attn_out_b4))
    try:
        h.run_pass(
            p, ProbeIntervention(mode="B4", c=1.0),
            collect_attn_stats=False, compute_ov_ratios=False, capture_probe_residuals=False,
        )
    finally:
        h_o4.remove()

    # In B2, column 0 weights were zeroed ONLY post-softmax; retrieve base attn weights via mode="none":
    base = h.run_pass(
        p, ProbeIntervention(mode="none", c=1.0),
        collect_attn_stats=False, compute_ov_ratios=False, capture_probe_residuals=False,
        capture_layer0_debug=True,
    )
    attn0 = base["layer0_debug"]["attn_weights"]  # (1, H, T, T)
    B, H, T, _ = attn0.shape
    d_h = m.config.hidden_size // H
    qkv = m.gpt_neox.layers[0].attention.query_key_value(ln_out_list[0])
    v = qkv.view(B, T, H, 3 * d_h).chunk(3, dim=-1)[2].permute(0, 2, 1, 3)

    grams0 = extract_w_o_grams(m, 0)
    _, med_ov = compute_ov_value_ratio(v, grams0)  # (1, H)
    weight_sum = (attn0[:, :, 1:, 0] * med_ov.to(torch.float32).unsqueeze(-1)).sum(dim=1)  # (1, T-1)
    x0 = block_x0[0].float()
    x0_unit = x0 / torch.linalg.vector_norm(x0, dim=-1, keepdim=True).clamp(min=1e-12)
    expected_b4 = attn_out_b2[0].clone()
    expected_b4[:, 1:, :] = expected_b4[:, 1:, :] + weight_sum.unsqueeze(-1) * x0_unit.unsqueeze(1)

    torch.testing.assert_close(attn_out_b4[0], expected_b4, atol=1e-5, rtol=1e-5)
    # Row 0 identical to B2 (untouched!)
    torch.testing.assert_close(attn_out_b4[0][:, 0, :], attn_out_b2[0][:, 0, :], atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("ab_mode", ("B1", "B2"))
def test_b5_scoped_ablation_head_masks_and_layer_subsets_g9(ab_mode: str) -> None:
    """G9: B5 supports head_mask_per_layer and layer_subset scopes for both B1 and B2."""
    with pytest.raises(ValueError, match="B5 requires"):
        ProbeIntervention(mode="B5")

    m = _tiny_neox(seed=31)
    p = _prep(seq_len=160, n_docs=1)
    h = HFProbeHarness(m, device="cpu")

    # Head-mask B5 at layer 0: only heads 0 and 1 active (heads 2 and 3 untouched!)
    head_mask = {0: torch.tensor([True, True, False, False], dtype=torch.bool), 1: torch.zeros(4, dtype=torch.bool), 2: torch.zeros(4, dtype=torch.bool)}
    base = h.run_pass(p, ProbeIntervention(mode="none"), collect_attn_stats=False, compute_ov_ratios=False, capture_probe_residuals=False, capture_layer0_debug=True)
    full_ab = h.run_pass(p, ProbeIntervention(mode=ab_mode, c=1.0), collect_attn_stats=False, compute_ov_ratios=False, capture_probe_residuals=False, capture_layer0_debug=True)
    b5_head = h.run_pass(
        p,
        ProbeIntervention(mode="B5", b5_base_ablation=ab_mode, head_mask_per_layer=head_mask, c=1.0),
        collect_attn_stats=False, compute_ov_ratios=False, capture_probe_residuals=False, capture_layer0_debug=True,
    )
    a_base = base["layer0_debug"]["attn_weights"]
    a_full = full_ab["layer0_debug"]["attn_weights"]
    a_b5 = b5_head["layer0_debug"]["attn_weights"]
    torch.testing.assert_close(a_b5[:, :2], a_full[:, :2], atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(a_b5[:, 2:], a_base[:, 2:], atol=1e-6, rtol=1e-6)

    # Layer-subset B5 skipping layer 0: layer 0 must equal baseline untouched
    b5_late = h.run_pass(
        p,
        ProbeIntervention(mode="B5", b5_base_ablation=ab_mode, layer_subset={2}, c=1.0),
        collect_attn_stats=False, compute_ov_ratios=False, capture_probe_residuals=False, capture_layer0_debug=True,
    )
    torch.testing.assert_close(b5_late["layer0_debug"]["attn_weights"], a_base, atol=1e-6, rtol=1e-6)


def test_w3_c10_i6_mlp_scale_attenuates_only_in_0_to_1() -> None:
    """W3/C10: ProbeIntervention enforces I6 mlp_scale in [0, 1] and rejects amplification (> 1.0)."""
    assert ProbeIntervention(mode="I6_mlp", mlp_scale=0.0, use_fast_path=True).mlp_scale == 0.0
    assert ProbeIntervention(mode="I6_mlp", mlp_scale=1.0, use_fast_path=True).mlp_scale == 1.0
    with pytest.raises(ValueError, match="W3/C10 violation"):
        ProbeIntervention(mode="I6_mlp", mlp_scale=1.5, use_fast_path=True)
    with pytest.raises(ValueError, match="W3/C10 violation"):
        ProbeIntervention(mode="I6_mlp", mlp_scale=-0.1, use_fast_path=True)


def test_i6_reachability_and_h1b_overlap_logic() -> None:
    """Verify I6 reachability fails cleanly without extrapolating and H1b/I6 overlap logic."""
    m = _tiny_neox()
    ho = _prep(seq_len=160, n_docs=2, seed=99)
    h = HFProbeHarness(m, device="cpu")
    base_loss = h.run_pass(
        ho, ProbeIntervention(mode="none", use_fast_path=True),
        collect_attn_stats=False, compute_ov_ratios=False, capture_probe_residuals=False,
    )["probe_loss_mean"]

    # Impossibly high target loss -> must report reachable=False without extrapolating
    unreach = calibrate_i6_control(
        h, ho, target_loss=base_loss + 500.0, base_loss=base_loss, control_kind="mlp"
    )
    assert unreach["reachable"] is False
    assert unreach["param"] is None

    # H1b/I6 same-change check
    i1_pos = {"defined": True, "estimate": 2.0, "ci_low": 1.0, "ci_high": 3.0}
    i6_same_overlap = {"defined": True, "estimate": 1.5, "ci_low": 0.5, "ci_high": 2.5}
    i6_opp_sign = {"defined": True, "estimate": -1.5, "ci_low": -2.5, "ci_high": -0.5}
    i6_disjoint = {"defined": True, "estimate": 0.2, "ci_low": 0.1, "ci_high": 0.4}
    assert check_h1b_i6_same_change(i1_pos, i6_same_overlap)["same_change"] is True
    assert check_h1b_i6_same_change(i1_pos, i6_opp_sign)["same_change"] is False
    assert check_h1b_i6_same_change(i1_pos, i6_disjoint)["same_change"] is False

