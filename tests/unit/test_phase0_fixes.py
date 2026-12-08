"""Phase 0 unit tests covering Fixes F1–F8, kernel-matched F2, GQA parity, Marin gain/RoPE, and pre-final-LN capture."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
from transformers import (
    GPT2Config,
    GPT2LMHeadModel,
    GPTNeoXConfig,
    GPTNeoXForCausalLM,
    LlamaConfig,
    LlamaForCausalLM,
    Olmo2Config,
    Olmo2ForCausalLM,
    OlmoConfig,
    OlmoForCausalLM,
    Qwen3Config,
    Qwen3ForCausalLM,
)
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from sdpa_dynamics.data import PreparedInputs, build_full_length_inputs
from sdpa_dynamics.metrics import (
    compute_attention_metrics,
    compute_head_streaming_stats,
    compute_ov_value_ratio,
    compute_probe_clustering,
)
from sdpa_dynamics.probe_hf import (
    HFProbeHarness,
    ProbeIntervention,
    compute_llama3_rope_inv_freq,
    extract_w_o_grams,
    verify_model_architecture,
)
from sdpa_dynamics.stats import spearman_exact_or_perm


def _make_tiny_model(arch: str, attn_impl: str = "eager") -> torch.nn.Module:
    torch.manual_seed(123)
    if arch == "gpt2":
        cfg = GPT2Config(
            vocab_size=128, n_positions=256, n_embd=48, n_layer=3, n_head=4, attn_implementation=attn_impl
        )
        return GPT2LMHeadModel(cfg).eval()
    if arch == "gpt_neox":
        cfg = GPTNeoXConfig(
            vocab_size=128, max_position_embeddings=256, hidden_size=48, num_hidden_layers=3,
            num_attention_heads=4, intermediate_size=96, attn_implementation=attn_impl,
        )
        return GPTNeoXForCausalLM(cfg).eval()
    if arch == "llama":
        # GQA: 6 query heads, 2 KV heads (Audit #4)
        cfg = LlamaConfig(
            vocab_size=128, max_position_embeddings=256, hidden_size=48, num_hidden_layers=3,
            num_attention_heads=6, num_key_value_heads=2, intermediate_size=96, attn_implementation=attn_impl,
        )
        return LlamaForCausalLM(cfg).eval()
    if arch == "qwen3":
        cfg = Qwen3Config(
            vocab_size=128, max_position_embeddings=256, hidden_size=48, num_hidden_layers=3,
            num_attention_heads=4, num_key_value_heads=2, head_dim=12, intermediate_size=96,
            attn_implementation=attn_impl,
        )
        return Qwen3ForCausalLM(cfg).eval()
    if arch == "olmo":
        cfg = OlmoConfig(
            vocab_size=128, max_position_embeddings=256, hidden_size=48, num_hidden_layers=3,
            num_attention_heads=4, intermediate_size=96, attn_implementation=attn_impl,
        )
        return OlmoForCausalLM(cfg).eval()
    if arch == "olmo2":
        cfg = Olmo2Config(
            vocab_size=128, max_position_embeddings=256, hidden_size=48, num_hidden_layers=3,
            num_attention_heads=4, num_key_value_heads=4, intermediate_size=96, attn_implementation=attn_impl,
        )
        return Olmo2ForCausalLM(cfg).eval()
    raise ValueError(arch)


def _make_prepared(seq_len: int = 160, n_docs: int = 2, cond: str = "TEXT") -> PreparedInputs:
    rng = np.random.default_rng(7)
    ids = rng.integers(5, 120, size=(n_docs, seq_len), dtype=np.int64)
    if cond == "BOS":
        ids[:, 0] = 1
    return PreparedInputs(
        input_ids=torch.from_numpy(ids),
        first_token_condition=cond,
        first_token_ids=[int(x) for x in ids[:, 0].tolist()],
        probe_start=seq_len - 128,
        probe_end=seq_len,
        probe_len=128,
        doc_ids=[f"d{i}" for i in range(n_docs)],
        source_lines=list(range(n_docs)),
        domain="natural",
    )


def test_f1_raw_content_logits_and_no_beta_eff_std() -> None:
    """F1 & Audit #3: recover exact spread/gap on content keys, exclude BOS/mask, remove beta_eff_std."""
    T = 40
    rng = np.random.default_rng(42)
    raw = rng.normal(0.0, 2.5, size=(1, 2, T, T)).astype(np.float32)
    # Plant massive BOS outlier and huge upper-triangle garbage (pre-mask) to ensure neither leaks
    raw[:, :, :, 0] = 5000.0
    for i in range(T):
        if i + 1 < T:
            raw[:, :, i, i + 1 :] = -9999.0

    raw_t = torch.from_numpy(raw)
    cmask = torch.triu(torch.full((T, T), float("-inf"), dtype=torch.float32), diagonal=1)
    attn = torch.softmax(raw_t + cmask, dim=-1)

    st = compute_head_streaming_stats(raw_t, attn, start_row=16, compute_c_curve=False)
    assert "beta_eff_std" not in st
    assert "beta_eff_max_logit" not in st
    # Content-key spread should be near 2.5 (NOT 5000 or 9999!)
    assert 1.5 < float(st["logit_spread"].mean()) < 3.5

    # Legacy compute_attention_metrics must also NOT return beta_eff_std and must name allrows distinctly
    leg = compute_attention_metrics(attn, logits=raw_t)
    assert "beta_eff_std" not in leg
    assert "beta_eff_max_logit" not in leg
    assert "logit_spread_allrows" in leg
    assert "logit_gap_allrows" in leg
    assert "logit_spread" not in leg
    assert 1.0 < leg["logit_spread_allrows"] < 3.5


@pytest.mark.parametrize("arch", ("gpt2", "gpt_neox", "llama", "qwen3"))
def test_f2_kernel_matched_identity_and_f1_f3(arch: str) -> None:
    """F1, F2 (Audit #2: SDPA vs SDPA & eager vs eager + post-exit restoration), F3 (c=2 exact 2x)."""
    prep = _make_prepared(seq_len=160, n_docs=1, cond="TEXT")

    # 1. Eager kernel-matched check
    m_eager = _make_tiny_model(arch, attn_impl="eager")
    with torch.no_grad():
        stock_out = m_eager(input_ids=prep.input_ids, output_attentions=True, use_cache=False)
        stock_logits = stock_out.logits.float()
        stock_attn0 = stock_out.attentions[0].float()

    keys_before = set(ALL_ATTENTION_FUNCTIONS.keys())
    impl_before = m_eager.config._attn_implementation
    harness = HFProbeHarness(m_eager, device="cpu")
    hook_out = harness.run_pass(
        prep,
        intervention=ProbeIntervention(mode="none", c=1.0, use_fast_path=False),
        collect_attn_stats=False,
        compute_ov_ratios=False,
        capture_probe_residuals=False,
        return_logits=True,
        capture_layer0_debug=True,
    )
    assert set(ALL_ATTENTION_FUNCTIONS.keys()) == keys_before
    assert m_eager.config._attn_implementation == impl_before
    assert torch.max(torch.abs(hook_out["logits"] - stock_logits)).item() < 1e-4

    # Post-exit stock model completely unchanged
    with torch.no_grad():
        post_logits = m_eager(input_ids=prep.input_ids, use_cache=False).logits.float()
    assert torch.max(torch.abs(post_logits - stock_logits)).item() < 1e-6

    # F1: softmax of extracted raw logits reproduces stock eager attention to < 1e-4
    z0 = hook_out["layer0_debug"]["raw_logits"]
    T = z0.shape[-1]
    cmask = torch.triu(torch.full((T, T), float("-inf"), dtype=torch.float32), diagonal=1)
    assert torch.max(torch.abs(torch.softmax(z0 + cmask, dim=-1) - stock_attn0)).item() < 1e-4

    # F3: c=2 scales layer-0 logits by exact factor 2.0 (including QK-Norm qwen3!)
    hook_c2 = harness.run_pass(
        prep,
        intervention=ProbeIntervention(mode="I1", c=2.0, use_fast_path=False),
        collect_attn_stats=False,
        compute_ov_ratios=False,
        capture_probe_residuals=False,
        capture_layer0_debug=True,
    )
    z0_c2 = hook_c2["layer0_debug"]["raw_logits"]
    assert torch.allclose(z0_c2, 2.0 * z0, rtol=1e-5, atol=1e-5)

    # 2. Fast SDPA kernel-matched check (including GQA llama & QK-Norm qwen3!)
    m_sdpa = _make_tiny_model(arch, attn_impl="sdpa")
    with torch.no_grad():
        stock_sdpa_logits = m_sdpa(input_ids=prep.input_ids, use_cache=False).logits.float()
    harness_s = HFProbeHarness(m_sdpa, device="cpu")
    hook_sdpa = harness_s.run_pass(
        prep,
        intervention=ProbeIntervention(mode="none", c=1.0, use_fast_path=True),
        collect_attn_stats=False,
        compute_ov_ratios=False,
        capture_probe_residuals=False,
        return_logits=True,
    )
    assert hook_sdpa["used_fast_path"] is True
    assert torch.max(torch.abs(hook_sdpa["logits"] - stock_sdpa_logits)).item() < 1e-4


def test_f4_exact_spearman_5pt_monotone() -> None:
    """F4: 5-point monotone series returns exact p = 2/120 ≈ 0.016667 and descriptive_only=True."""
    res = spearman_exact_or_perm([0.25, 0.5, 1.0, 2.0, 4.0], [1.0, 2.0, 3.0, 4.0, 5.0])
    assert res["rho"] == pytest.approx(1.0, abs=1e-12)
    assert res["p_value"] == pytest.approx(2.0 / 120.0, abs=1e-12)
    assert res["method"] == "exact"
    assert res["descriptive_only"] is True
    assert res["n"] == 5


def test_f5_explicit_bos_vs_text_and_invariance() -> None:
    """F5: BOS vs TEXT differ ONLY at pos 0; invariance assertion catches drift."""
    class _Tok:
        bos_token_id = 1
        eos_token_id = 2
        def encode(self, text, add_special_tokens=False):
            return [10 + (ord(c) % 80) for c in text]

    docs = [{"doc_id": "d0", "source_line": 0, "text": "a" * 200}, {"doc_id": "d1", "source_line": 1, "text": "b" * 200}]
    p_text = build_full_length_inputs(docs, _Tok(), seq_len=160, first_token_condition="TEXT")
    p_bos = build_full_length_inputs(docs, _Tok(), seq_len=160, first_token_condition="BOS")
    assert p_bos.first_token_ids == [1, 1]
    assert p_text.first_token_ids != p_bos.first_token_ids
    assert torch.equal(p_text.input_ids[:, 1:], p_bos.input_ids[:, 1:])
    p_bos.assert_first_token_invariant(p_bos)
    with pytest.raises(AssertionError):
        p_bos.assert_first_token_invariant(p_text)


def test_f6_centering_bias_vs_heldout_global_mean() -> None:
    """F6: per-sequence centering of random vectors biases cosine to -1/(m-1); global mean gives ~0."""
    rng = np.random.default_rng(123)
    m, d = 128, 64
    x = rng.normal(size=(24, m, d))
    x_ho = rng.normal(size=(32, m, d))

    # Per-sequence centering bias check
    per_seq_cos = []
    triu = np.triu_indices(m, k=1)
    for b in range(24):
        xc = x[b] - x[b].mean(axis=0, keepdims=True)
        xc /= np.linalg.norm(xc, axis=1, keepdims=True)
        per_seq_cos.append((xc @ xc.T)[triu].mean())
    assert abs(float(np.mean(per_seq_cos)) - (-1.0 / (m - 1))) < 0.003

    # Held-out global mean centering has ~0 bias
    gmean = x_ho.mean(axis=(0, 1))
    cl = compute_probe_clustering(x, np.zeros((24, d)), global_mean=gmean, expected_rows=128)
    assert abs(cl["centered_cosine"]) < 0.005


def test_f7_probe_row_count_enforced_and_f8_fp32_enforced() -> None:
    """F7: probe clustering enforces exact 128 rows; F8: harness rejects non-fp32 parameters & float buffers."""
    with pytest.raises(ValueError, match="F7 violation"):
        compute_probe_clustering(np.ones((1, 64, 16)), np.ones((1, 16)), expected_rows=128)

    m_bf16 = _make_tiny_model("gpt_neox").to(torch.bfloat16)
    with pytest.raises(TypeError, match="F8 violation"):
        HFProbeHarness(m_bf16, device="cpu")

    m_buf = _make_tiny_model("gpt_neox")
    m_buf.register_buffer("bad_float_buf", torch.ones(4, dtype=torch.bfloat16))
    with pytest.raises(TypeError, match="F8 violation: buffer"):
        HFProbeHarness(m_buf, device="cpu")


def test_pre_final_layernorm_block_capture_differs_from_hidden_states_minus1() -> None:
    """Audit Good Choice: block hook captures pre-final-LN residual matching direct final block output (atol=1e-6)."""
    m = _make_tiny_model("gpt_neox", attn_impl="eager")
    # Make final layer norm weight distinctly scaled so pre-LN vs post-LN is unmistakable
    with torch.no_grad():
        m.gpt_neox.final_layer_norm.weight.fill_(7.5)
    prep = _make_prepared(seq_len=160, n_docs=1, cond="TEXT")

    direct_captured: list[np.ndarray] = []

    def _direct_block_hook(_mod, _inp, output):
        hs = output[0] if isinstance(output, tuple) else output
        direct_captured.append(hs[:, prep.probe_start : prep.probe_end, :].detach().cpu().numpy())

    handle = m.gpt_neox.layers[-1].register_forward_hook(_direct_block_hook)
    try:
        with torch.no_grad():
            out_hf = m(input_ids=prep.input_ids, output_hidden_states=True, use_cache=False)
            post_ln_last = out_hf.hidden_states[-1][:, prep.probe_start : prep.probe_end, :].cpu().numpy()
    finally:
        handle.remove()

    harness = HFProbeHarness(m, device="cpu")
    res = harness.run_pass(
        prep, ProbeIntervention(mode="none"), collect_attn_stats=False,
        compute_ov_ratios=False, capture_probe_residuals=True, capture_all_layer_residuals=False,
    )
    pre_ln_last = res["probe_residuals"][harness.n_layers - 1]
    # Pre-LN matches direct final block output strictly, and differs from post-LN (scaled by 7.5)
    assert len(direct_captured) == 1
    np.testing.assert_allclose(pre_ln_last, direct_captured[0], atol=1e-6, rtol=1e-6)
    assert float(np.max(np.abs(pre_ln_last - post_ln_last))) > 1.0


def test_g0_spread_entropy_inconsistency_counter() -> None:
    """Audit v2 §1: G0 inconsistency counter catches sigma_i > 10 with h_i > 0.5."""
    T = 32
    raw = torch.zeros((1, 1, T, T), dtype=torch.float32)
    # Create high spread (> 10) on content keys while keeping attention artificially uniform (h_i = 1.0)
    for i in range(16, T):
        vals = torch.linspace(-25.0, 25.0, i)
        raw[0, 0, i, 1 : i + 1] = vals
    unif_attn = torch.zeros((1, 1, T, T), dtype=torch.float32)
    for i in range(T):
        unif_attn[0, 0, i, : i + 1] = 1.0 / (i + 1)
    st = compute_head_streaming_stats(raw, unif_attn, start_row=16, compute_c_curve=False)
    assert int(st["total_row_count"].sum()) == 16
    assert int(st["inconsistent_spread_entropy_count"].sum()) == 16


@pytest.mark.parametrize("arch", ("gpt2", "gpt_neox", "llama", "qwen3", "olmo", "olmo2"))
def test_exact_gram_matrix_ov_value_ratio(arch: str) -> None:
    """Verify exact per-head Gram matrix G^(h) matches explicit W_O^(h) v norm across all 6 families."""
    m = _make_tiny_model(arch)
    grams = extract_w_o_grams(m, layer_idx=0)  # (H, d_h, d_h)
    H, d_h = grams.shape[0], grams.shape[1]
    torch.manual_seed(9)
    v = torch.randn((1, H, 10, d_h), dtype=torch.float64)
    rho_v, med_ov = compute_ov_value_ratio(v, grams)
    assert rho_v.shape == (1, H)
    assert torch.isfinite(rho_v).all()
    assert torch.isfinite(med_ov).all()

    # Cross-check against direct matrix multiplication for head 0
    o_mod = (
        m.transformer.h[0].attn.c_proj if arch == "gpt2"
        else m.gpt_neox.layers[0].attention.dense if arch == "gpt_neox"
        else m.model.layers[0].self_attn.o_proj
    )
    w = o_mod.weight.detach().to(torch.float64)
    if arch == "gpt2":
        w = w.T
    w0 = w[:, :d_h]  # (d_model, d_h)
    direct_o = v[0, 0] @ w0.T  # (T, d_model)
    direct_norms = torch.linalg.vector_norm(direct_o, dim=-1)
    expected_rho = direct_norms[0] / torch.median(direct_norms[1:])
    assert float(rho_v[0, 0].item()) == pytest.approx(float(expected_rho.item()), rel=1e-6)


def test_marin_style_qwen3_arch_audit_gains_and_llama3_rope() -> None:
    """Audit v4/v5/v6: verify QK-norm execution counter, G_rms/B_l gains, and Llama-3 RoPE inv_freq formula."""
    cfg = Qwen3Config(
        vocab_size=128,
        max_position_embeddings=4096,
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        head_dim=16,
        intermediate_size=128,
        rope_parameters={
            "rope_type": "llama3",
            "rope_theta": 500000.0,
            "factor": 8.0,
            "low_freq_factor": 1.0,
            "high_freq_factor": 4.0,
            "original_max_position_embeddings": 8192,
        },
        attn_implementation="eager",
    )
    m = Qwen3ForCausalLM(cfg).eval()
    audit = verify_model_architecture(m, device=torch.device("cpu"))
    assert audit["has_qk_norm"] is True
    assert audit["qk_norm_executed"] is True
    assert audit["max_g_rms"] == pytest.approx(1.0, rel=1e-5)
    assert audit["max_b_bound"] == pytest.approx(math.sqrt(16), rel=1e-5)
    assert audit["gain_sanity_pass"] is True
    assert audit["rope_audit"]["inv_freq_checked"] is True
    assert audit["rope_audit"]["inv_freq_matches_llama3_formula"] is True
    assert audit["rope_audit"]["inv_freq_max_abs_diff"] < 1e-5

    # Standalone formula sanity check
    inv = compute_llama3_rope_inv_freq(16, 500000.0, 8.0, 1.0, 4.0, 8192)
    assert inv.shape == (8,)
    assert torch.isfinite(inv).all()


def test_g1_uncentered_rank_diff_decides_and_diagnostics_do_not_override() -> None:
    """Aligned v6 G1 (PROJECT_SCOPE §4): uncentered rank(4)-rank(0.25) decides; diagnostics never override."""
    import sys
    from pathlib import Path

    exp_dir = str(Path(__file__).resolve().parents[2] / "experiments")
    if exp_dir not in sys.path:
        sys.path.insert(0, exp_dir)
    from run_phase0_gates import G1_C_GRID, evaluate_g1_verdict

    assert G1_C_GRID == (0.25, 0.5, 1.0, 2.0, 4.0)

    def _raw(
        text_ci: tuple[float, float] | None,
        bos_ci: tuple[float, float] | None,
    ) -> dict:
        text_delta = (
            {"defined": True, "estimate": 0.5 * sum(text_ci), "ci_low": text_ci[0], "ci_high": text_ci[1]}
            if text_ci is not None
            else {"defined": False, "estimate": None, "ci_low": None, "ci_high": None}
        )
        bos_delta = (
            {"defined": True, "estimate": 0.5 * sum(bos_ci), "ci_low": bos_ci[0], "ci_high": bos_ci[1]}
            if bos_ci is not None
            else {"defined": False, "estimate": None, "ci_low": None, "ci_high": None}
        )
        return {
            "TEXT": {
                "uncentered_delta_c4_minus_c025": text_delta,
                # Opposite-sign centered/OLS diagnostics must NEVER override uncentered_delta_c4_minus_c025
                "diagnostics": {
                    "centered_delta_c4_minus_c025": {"defined": True, "estimate": -9.0, "ci_low": -10.0, "ci_high": -8.0},
                    "centered_slope_vs_ln_c": {"defined": True, "slope": -9.0, "ci_low": -10.0, "ci_high": -8.0},
                    "uncentered_slope_vs_ln_c": {"defined": True, "slope": -9.0, "ci_low": -10.0, "ci_high": -8.0},
                },
            },
            "BOS": {
                "uncentered_delta_c4_minus_c025": bos_delta,
                "diagnostics": {
                    "centered_delta_c4_minus_c025": {"defined": True, "estimate": 9.0, "ci_low": 8.0, "ci_high": 10.0},
                    "centered_slope_vs_ln_c": {"defined": True, "slope": 9.0, "ci_low": 8.0, "ci_high": 10.0},
                    "uncentered_slope_vs_ln_c": {"defined": True, "slope": 9.0, "ci_low": 8.0, "ci_high": 10.0},
                },
            },
        }

    # Pass in TEXT + positive BOS
    v_pass = evaluate_g1_verdict(_raw((0.5, 1.5), (0.2, 1.0)))
    assert v_pass["G1_decision_metric"] == "uncentered_erank_delta_c4_minus_c025"
    assert v_pass["G1_text_pass"] is True
    assert v_pass["G1_bos_pass"] is True
    assert v_pass["G1_bos_reversal"] is False
    assert v_pass["G1_bos_inconclusive"] is False
    assert v_pass["G1_bos_undefined"] is False
    assert v_pass["G1_branch"] == "pass_full_gpu_grid"
    assert "recommended_gpu_runbook" in v_pass

    # Pass in TEXT + BOS inconclusive (CI spans 0) -> proceed on pass branch, logged explicitly
    v_inc = evaluate_g1_verdict(_raw((0.5, 1.5), (-0.2, 0.4)))
    assert v_inc["G1_text_pass"] is True
    assert v_inc["G1_bos_reversal"] is False
    assert v_inc["G1_bos_inconclusive"] is True
    assert v_inc["G1_branch"] == "pass_full_gpu_grid"

    # Pass in TEXT + BOS reversal (CI strictly < 0) -> halt without choosing branch
    v_rev = evaluate_g1_verdict(_raw((0.5, 1.5), (-1.2, -0.3)))
    assert v_rev["G1_text_pass"] is True
    assert v_rev["G1_bos_reversal"] is True
    assert v_rev["G1_branch"] == "bos_reversal_halt_owner_decision"

    # Fail in TEXT (CI includes 0) -> route-only branch regardless of positive BOS
    v_fail = evaluate_g1_verdict(_raw((-0.1, 0.8), (0.5, 1.5)))
    assert v_fail["G1_text_pass"] is False
    assert v_fail["G1_branch"] == "fail_in_text_use_route_only"
    assert "--route-only" in v_fail["recommended_gpu_runbook"]

    # Undefined BOS interval -> halt/review cleanly instead of treating as pass
    v_undef = evaluate_g1_verdict(_raw((0.5, 1.5), None))
    assert v_undef["G1_text_undefined"] is False
    assert v_undef["G1_bos_undefined"] is True
    assert v_undef["G1_branch"] == "bos_undefined_halt_or_review"

    # Undefined TEXT interval -> explicitly labeled "text_undefined"
    v_text_undef = evaluate_g1_verdict(_raw(None, (0.5, 1.5)))
    assert v_text_undef["G1_text_undefined"] is True
    assert v_text_undef["G1_text_pass"] is False
    assert v_text_undef["G1_branch"] == "text_undefined"


def test_f2_zero_leftover_hooks_and_impl_restored() -> None:
    """F2/P11: HFProbeHarness cleans up every hook and restores _attn_implementation."""
    m = _make_tiny_model("gpt_neox", attn_impl="eager")
    prep = _make_prepared(seq_len=160, n_docs=1, cond="TEXT")
    harness = HFProbeHarness(m, device="cpu")
    orig_impl = m.config._attn_implementation

    harness.run_pass(
        prep,
        ProbeIntervention(mode="I1", c=2.0, use_fast_path=False),
        collect_attn_stats=True,
        compute_c_curve=False,
        compute_ov_ratios=False,
        capture_probe_residuals=True,
        capture_all_layer_residuals=False,
    )
    assert m.config._attn_implementation == orig_impl
    leftover = sum(
        len(mod._forward_hooks) + len(mod._forward_pre_hooks) + len(mod._backward_hooks)
        for mod in m.modules()
    )
    assert leftover == 0


def test_p5_gates_overwrite_guard_and_smoke_filename(tmp_path) -> None:
    """P5: gates.json refuses overwrite without --overwrite and non-pilot tiers write gates_<tier>.json."""
    import sys
    from pathlib import Path

    exp_dir = str(Path(__file__).resolve().parents[2] / "experiments")
    if exp_dir not in sys.path:
        sys.path.insert(0, exp_dir)
    import run_phase0_gates

    gates_file = tmp_path / "gates.json"
    gates_file.write_text('{"verdicts": {"G0_pass": true}}', encoding="utf-8")
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        run_phase0_gates.main(["--tier", "pilot", "--output-dir", str(tmp_path)])

    smoke_file = tmp_path / "gates_smoke.json"
    smoke_file.write_text('{"verdicts": {"G0_pass": true}}', encoding="utf-8")
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        run_phase0_gates.main(["--tier", "smoke", "--output-dir", str(tmp_path)])


def test_g13_v2_pipelines_never_import_legacy_probers() -> None:
    """G13: no module reachable from Phase 0 / E1-E4 or package __init__ exposes probe_hf_model/probe_loaded_model."""
    import ast
    from pathlib import Path
    import sdpa_dynamics

    repo_root = Path(__file__).resolve().parents[2]
    exp_dir = repo_root / "experiments"
    src_pkg = repo_root / "src" / "sdpa_dynamics"
    forbidden = {"probe_hf_model", "probe_loaded_model"}

    def _module_file(mod_name: str) -> Path | None:
        if mod_name == "_v2_common":
            return exp_dir / "_v2_common.py"
        if mod_name == "sdpa_dynamics":
            return src_pkg / "__init__.py"
        if mod_name.startswith("sdpa_dynamics."):
            sub = mod_name.split(".", 1)[1].replace(".", "/")
            cand = src_pkg / f"{sub}.py"
            if cand.exists():
                return cand
        return None

    entrypoints = [
        src_pkg / "__init__.py",
        exp_dir / "run_phase0_gates.py",
        exp_dir / "run_e1.py",
        exp_dir / "run_e2a.py",
        exp_dir / "run_e2b.py",
        exp_dir / "run_e3.py",
        exp_dir / "run_e4.py",
    ]
    visited: set[Path] = set()
    queue = list(entrypoints)
    while queue:
        path = queue.pop(0).resolve()
        if path in visited or not path.exists():
            continue
        visited.add(path)
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                for alias in node.names:
                    assert alias.name not in forbidden, (
                        f"G13 violation: {path} imports legacy {alias.name} from {node.module}"
                    )
                dep = _module_file(node.module)
                if dep is not None:
                    queue.append(dep)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    dep = _module_file(alias.name)
                    if dep is not None:
                        queue.append(dep)
            elif isinstance(node, ast.Name) and path != src_pkg / "probe_hf.py":
                assert node.id not in forbidden, (
                    f"G13 violation: {path} references legacy identifier {node.id}"
                )

    for name in forbidden:
        assert not hasattr(sdpa_dynamics, name), f"G13 violation: sdpa_dynamics re-exports {name}"
        assert name not in sdpa_dynamics.__all__, f"G13 violation: {name} still in sdpa_dynamics.__all__"


def test_exact_median_even_length_and_short_sequence_guard() -> None:
    """Verify exact true median for even-length content tokens and safe T <= start_row handling."""
    m = _make_tiny_model("gpt_neox")
    grams = extract_w_o_grams(m, layer_idx=0)
    H, d_h = grams.shape[0], grams.shape[1]
    torch.manual_seed(21)
    # T = 11 -> 10 content tokens j=1..10 (even count)
    v = torch.randn((1, H, 11, d_h), dtype=torch.float64)
    rho_v, med_ov = compute_ov_value_ratio(v, grams)
    gv = torch.einsum("bhtd,hde->bhte", v, grams)
    norms = torch.sqrt((gv * v).sum(dim=-1).clamp(min=0.0))
    expected_med = np.median(norms[0, :, 1:].numpy(), axis=-1)
    np.testing.assert_allclose(med_ov[0].numpy(), expected_med, rtol=1e-12, atol=1e-12)
    assert torch.isfinite(rho_v).all()

    # T=10 with start_row=16 must not raise on empty slice / clamp
    raw = torch.randn((1, 2, 10, 10), dtype=torch.float32)
    cm = torch.triu(torch.full((10, 10), float("-inf")), diagonal=1)
    attn = torch.softmax(raw + cm, dim=-1)
    st = compute_head_streaming_stats(raw, attn, start_row=16, compute_c_curve=False)
    assert int(st["total_row_count"].sum()) == 0


def test_olmo2_diagnostic_records_measured_rho_v_and_diff_vs_1_98() -> None:
    """Item 4: OLMo-2 diagnostic records measured rho_V next to pilot 1.98 alongside exact differences."""
    import sys
    from pathlib import Path

    exp_dir = str(Path(__file__).resolve().parents[2] / "experiments")
    if exp_dir not in sys.path:
        sys.path.insert(0, exp_dir)
    import run_phase0_gates

    olmo2_ref_8docs = {
        "BOS": {
            "EleutherAI/pythia-160m": {"mean_sink_mass": 0.25, "median_ov_value_ratio": 1.20},
            "HuggingFaceTB/SmolLM2-135M": {"mean_sink_mass": 0.45, "median_ov_value_ratio": 2.10},
        },
        "TEXT": {
            "EleutherAI/pythia-160m": {"mean_sink_mass": 0.15, "median_ov_value_ratio": 1.10},
            "HuggingFaceTB/SmolLM2-135M": {"mean_sink_mass": 0.40, "median_ov_value_ratio": 1.90},
        },
    }
    olmo2_conds = {
        "BOS": {
            "first_token_ids": [1, 2],
            "mean_sink_mass": 0.30,
            "median_ov_value_ratio": 1.72,
            "mean_ov_value_ratio": 1.85,
            "median_logit_spread": 4.0,
        },
        "TEXT": {
            "first_token_ids": [3, 4],
            "mean_sink_mass": 0.20,
            "median_ov_value_ratio": 1.50,
            "mean_ov_value_ratio": 1.60,
            "median_logit_spread": 3.5,
        },
    }
    diag = run_phase0_gates._summarize_olmo2_diagnostic(
        olmo2_id="allenai/OLMo-2-0425-1B",
        commit_sha="0" * 40,
        olmo2_main_cond="TEXT",
        first8_docs=[{"doc_id": f"d{i}"} for i in range(8)],
        olmo2_tok_lens=[600] * 8,
        eval_len=512,
        olmo2_ref_8docs=olmo2_ref_8docs,
        olmo2_conds=olmo2_conds,
    )
    assert diag["pilot_rho_v_reference"] == pytest.approx(1.98)
    assert diag["pilot_summary_rho_v_sink"] == pytest.approx(1.9791534246244509)
    assert diag["measured_rho_v_bos_median"] == pytest.approx(1.72)
    assert diag["measured_rho_v_bos_mean"] == pytest.approx(1.85)
    assert diag["rho_v_bos_median_minus_pilot"] == pytest.approx(1.72 - 1.98)
    assert diag["rho_v_bos_mean_minus_pilot"] == pytest.approx(1.85 - 1.98)
    assert diag["measured_rho_v_text_median"] == pytest.approx(1.50)
    assert diag["measured_rho_v_text_mean"] == pytest.approx(1.60)
    assert diag["rho_v_text_median_minus_pilot"] == pytest.approx(1.50 - 1.98)
    assert diag["rho_v_text_mean_minus_pilot"] == pytest.approx(1.60 - 1.98)
    cmp_blk = diag["rho_v_vs_pilot_1_98"]
    assert cmp_blk["bos_median_minus_pilot"] == pytest.approx(1.72 - 1.98)
    assert cmp_blk["bos_mean_minus_pilot"] == pytest.approx(1.85 - 1.98)
    assert cmp_blk["bos_mean_minus_pilot_summary"] == pytest.approx(1.85 - 1.9791534246244509)
    assert diag["include_olmo2_in_e2_to_e4"] is True


def test_phase0_raw_numbers_written_before_verdict_evaluation(tmp_path, monkeypatch) -> None:
    """Item 7: raw Phase 0 measurements must be written atomically to disk BEFORE verdict evaluation runs."""
    import json
    import sys
    from pathlib import Path

    exp_dir = str(Path(__file__).resolve().parents[2] / "experiments")
    if exp_dir not in sys.path:
        sys.path.insert(0, exp_dir)
    import run_phase0_gates

    out_path = tmp_path / "gates.json"
    orig_eval = run_phase0_gates.evaluate_g1_verdict
    disk_snapshots_at_eval: list[dict] = []

    def _spy_eval(g1_raw):
        assert out_path.exists(), "Raw Phase 0 file was not written before evaluate_g1_verdict ran"
        on_disk = json.loads(out_path.read_text(encoding="utf-8"))
        disk_snapshots_at_eval.append(on_disk)
        return orig_eval(g1_raw)

    monkeypatch.setattr(run_phase0_gates, "evaluate_g1_verdict", _spy_eval)

    results = {
        "metadata": {"tier": "pilot"},
        "gate_G0_raw": {
            "EleutherAI/pythia-160m": {
                "f1_to_f8": {"all_f1_to_f8_pass": True},
                "conditions": {
                    "TEXT": {"all_layers": {"checks": {"all_numeric_checks_pass": True}}},
                    "BOS": {"all_layers": {"checks": {"all_numeric_checks_pass": True}}},
                },
            }
        },
        "gate_G1_raw": {
            "TEXT": {"uncentered_delta_c4_minus_c025": {"defined": True, "ci_low": 0.4, "ci_high": 1.2}},
            "BOS": {"uncentered_delta_c4_minus_c025": {"defined": True, "ci_low": 0.2, "ci_high": 0.9}},
        },
        "marin_audit": {
            "role_classification": {
                "assigned_role": "capped_temperature_contrast",
                "stop_trigger_contradicts_labels": False,
            }
        },
        "olmo2_diagnostic": {"include_olmo2_in_e2_to_e4": False},
    }

    run_phase0_gates._write_raw_then_evaluate_verdicts(out_path, results, ("EleutherAI/pythia-160m",))

    assert len(disk_snapshots_at_eval) == 1
    pre = disk_snapshots_at_eval[0]
    assert "raw_written_at_utc" in pre
    assert "gate_G0_raw" in pre and "gate_G1_raw" in pre
    assert "verdicts" not in pre
    assert "verdicts_evaluated_at_utc" not in pre

    final = json.loads(out_path.read_text(encoding="utf-8"))
    assert "verdicts_evaluated_at_utc" in final
    assert final["verdicts"]["G0_pass"] is True
    assert final["verdicts"]["G1_branch"] == "pass_full_gpu_grid"
