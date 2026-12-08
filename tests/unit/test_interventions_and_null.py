"""Unit tests for interventions I1–I6, ablations B1–B5, row-0 invariance, and E4 mechanical null."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from transformers import GPTNeoXConfig, GPTNeoXForCausalLM

from sdpa_dynamics.data import PreparedInputs
from sdpa_dynamics.probe_hf import HFProbeHarness, ProbeIntervention, calibrate_i6_control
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


@pytest.mark.parametrize("mode", ("B1", "B2", "B3", "B4", "I3", "I4", "I5", "I6_noise"))
def test_row0_never_edited_across_all_interventions_and_ablations(mode: str) -> None:
    """Audit #7: position 0 residual output at layer 0 (and all layers!) must be unchanged."""
    m = _tiny_neox()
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
    # Because causal attention at row 0 attends ONLY to key 0, leaving row 0 untouched at every
    # layer guarantees pos0_residuals are identical to baseline across ALL layers!
    for l_idx in range(h.n_layers):
        np.testing.assert_allclose(
            alt["pos0_residuals"][l_idx],
            base["pos0_residuals"][l_idx],
            atol=1e-5,
            rtol=1e-5,
        )


def test_i5_target_shuffle_conservation_audit8() -> None:
    """Audit #8: I5 must preserve row sums, col-0 sink weight bit-identically, zero future weights, and sorted content weights."""
    m = _tiny_neox()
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
            # Row sum unchanged
            assert float(a_shuf[0, h_i, row_i].sum()) == pytest.approx(1.0, abs=1e-6)
            # Column 0 sink weight bit-identical
            assert float(a_shuf[0, h_i, row_i, 0]) == float(a_base[0, h_i, row_i, 0])
            # Future positions strictly 0
            if row_i + 1 < a_base.shape[2]:
                assert float(a_shuf[0, h_i, row_i, row_i + 1 :].abs().max()) == 0.0
            # Sorted content weights identical
            c_base = torch.sort(a_base[0, h_i, row_i, 1 : row_i + 1]).values
            c_shuf = torch.sort(a_shuf[0, h_i, row_i, 1 : row_i + 1]).values
            assert torch.equal(c_base, c_shuf)
            if not torch.equal(a_base[0, h_i, row_i, 1 : row_i + 1], a_shuf[0, h_i, row_i, 1 : row_i + 1]):
                changed_any = True
    assert changed_any, "I5 shuffle did not permute any content weights!"


@pytest.mark.parametrize("mode", ("I3", "I4"))
def test_i3_i4_identity_at_c1_audit9(mode: str) -> None:
    """Audit #9: at c=1, layer-0 attention matches baseline < 1e-6 and end-to-end probe loss < 1e-3 nats."""
    m = _tiny_neox()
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
