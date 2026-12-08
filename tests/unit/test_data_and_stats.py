"""Unit tests for data.py (MODEL_SPECS, Pile filtering, left-truncation, tiers) and stats.py."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from sdpa_dynamics.data import (
    MODEL_SPECS,
    TIER_CONFIGS,
    build_left_truncation_inputs,
    build_synthetic_inputs,
    filter_documents_cross_tokenizer,
)
from sdpa_dynamics.stats import (
    censored_median,
    document_bootstrap_ci,
    exact_sign_test,
    ols_slope_with_bootstrap,
    spearman_exact_or_perm,
)


def test_model_specs_and_pilot_heldout_32() -> None:
    """Verify MODEL_SPECS completeness (Rule 7) and Audit #10 (n_held_out=32 in pilot & full)."""
    assert TIER_CONFIGS["pilot"].n_held_out == 32
    assert TIER_CONFIGS["full"].n_held_out == 32
    assert TIER_CONFIGS["smoke"].n_held_out == 2

    for mid in (
        "EleutherAI/pythia-160m",
        "HuggingFaceTB/SmolLM2-135M",
        "marin-community/delphi-2e19-157Mparams-25.8Btokens",
        "gpt2",
        "allenai/OLMo-2-0425-1B",
    ):
        sp = MODEL_SPECS[mid]
        assert sp.first_token_source
        assert sp.training_context_source
        assert sp.eval_max_length <= sp.training_context_length

    assert MODEL_SPECS["marin-community/delphi-2e19-157Mparams-25.8Btokens"].main_first_token == "BOS"
    assert MODEL_SPECS["EleutherAI/pythia-160m"].main_first_token == "TEXT"
    assert MODEL_SPECS["HuggingFaceTB/SmolLM2-135M"].main_first_token == "TEXT"


def test_cross_tokenizer_filter_and_left_truncation_identical_probe() -> None:
    """Verify Natural vs Github split, strict cross-tokenizer min_tokens filter, and identical probe windows."""
    class _TokA:
        vocab_size = 200
        bos_token_id = 1
        eos_token_id = 2
        all_special_ids = [0, 1, 2]
        def encode(self, text, add_special_tokens=False):
            return [10 + (ord(c) % 100) for c in text]

    class _TokB:
        vocab_size = 200
        bos_token_id = 1
        eos_token_id = 2
        all_special_ids = [0, 1, 2]
        def encode(self, text, add_special_tokens=False):
            # Stricter tokenizer: half as many tokens!
            return [10 + (ord(c) % 100) for c in text[::2]]

    records = [
        {"source_line": 0, "text": "x" * 150, "meta": {"pile_set_name": "Pile-CC"}},  # fails TokB (75 < 100)
        {"source_line": 1, "text": "a" * 240, "meta": {"pile_set_name": "Pile-CC"}},  # passes both -> nat_main_000
        {"source_line": 2, "text": "b" * 240, "meta": {"pile_set_name": "Github"}},   # passes both -> code_000
        {"source_line": 3, "text": "c" * 240, "meta": {"pile_set_name": "Wikipedia"}},  # passes both -> nat_heldout_000
    ]
    selected = filter_documents_cross_tokenizer(
        records,
        tokenizers={"A": _TokA(), "B": _TokB()},
        n_natural_main=1,
        n_natural_held_out=1,
        n_code=1,
        min_tokens=100,
    )
    assert len(selected) == 3
    assert [d["split"] for d in selected] == ["natural_main", "natural_held_out", "code"]
    assert [d["source_line"] for d in selected] == [1, 3, 2]

    # Left truncation must yield bit-identical 128-token probe windows across lengths
    long_doc = [{"doc_id": "d0", "source_line": 1, "text": "".join(chr(65 + (i % 26)) for i in range(600))}]
    trunc = build_left_truncation_inputs(
        long_doc, _TokA(), trunc_lengths=(256, 512), first_token_condition="BOS", anchor_end=512
    )
    p256 = trunc[256].input_ids[:, trunc[256].probe_start : trunc[256].probe_end]
    p512 = trunc[512].input_ids[:, trunc[512].probe_start : trunc[512].probe_end]
    assert p256.shape == (1, 128)
    assert torch.equal(p256, p512)

    # Synthetic controls exclude specials
    syn_r = build_synthetic_inputs(_TokA(), "random_tokens", n_seqs=4, seq_len=160, first_token_condition="TEXT", seed=42)
    assert int(syn_r.input_ids.min()) >= 3
    syn_rep = build_synthetic_inputs(_TokA(), "repeated_token", n_seqs=4, seq_len=160, first_token_condition="TEXT", seed=42)
    for r in range(4):
        assert len(set(syn_rep.input_ids[r].tolist())) == 1


def test_stats_bootstrap_censored_median_ols_and_sign_test() -> None:
    """Verify document bootstrap determinism, censored median >=50% undefined rule, OLS slope, and sign test."""
    vals = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
    b1 = document_bootstrap_ci(vals, n_resamples=500, seed=42)
    b2 = document_bootstrap_ci(vals, n_resamples=500, seed=42)
    assert b1 == b2
    assert b1["resampling_unit"] == "document"
    assert b1["ci_low"] < b1["estimate"] < b1["ci_high"]

    # Censored median: >= 50% censored on one side -> defined=False, median=None (H2)
    cm_undef = censored_median([None, None, 0.5, 1.0], ["censored_high", "censored_high", "ok", "ok"])
    assert cm_undef["defined"] is False
    assert cm_undef["median"] is None
    assert cm_undef["frac_censored_high"] == pytest.approx(0.5)

    # Censored median with 1 low, 1 high, 3 ok -> exact middle ok value
    cm_ok = censored_median([None, -0.2, 0.1, 0.4, None], ["censored_low", "ok", "ok", "ok", "censored_high"])
    assert cm_ok["defined"] is True
    assert cm_ok["median"] == pytest.approx(0.1)

    # OLS slope with exact linear per-doc response
    x = np.array([-1.0, 0.0, 1.0, 2.0])
    y = np.array([[2.0 * xi + 1.0 + 0.1 * d for xi in x] for d in range(10)])
    sl = ols_slope_with_bootstrap(x, y, n_resamples=300, seed=42)
    assert sl["slope"] == pytest.approx(2.0, abs=1e-10)
    assert sl["ci_low"] == pytest.approx(2.0, abs=1e-10)

    # Exact sign test with ties reported separately
    st = exact_sign_test([1000.0, 2000.0, 1000.0, 0.0, 0.0, 3000.0, 1000.0, 2000.0, 1000.0])
    assert st["n_positive"] == 7
    assert st["n_negative"] == 0
    assert st["n_tied"] == 2
    assert st["p_value"] == pytest.approx(2.0 / 128.0, abs=1e-12)

    # Permutation Spearman for n > 8
    sp15 = spearman_exact_or_perm(np.arange(15), -np.arange(15), n_perm=2000, seed=42)
    assert sp15["method"] == "permutation"
    assert sp15["descriptive_only"] is False
    assert sp15["rho"] == pytest.approx(-1.0, abs=1e-12)
    assert sp15["p_value"] < 0.01


def test_model_specs_no_max_pos_embeddings_smollm2_8k_and_olmo2_text() -> None:
    """PREREG_CHANGES PRC-02/03/04: no max_position_embeddings sourcing, separate SmolLM2-8k, OLMo-2 TEXT."""
    from sdpa_dynamics.data import FILTER_TOKENIZER_IDS, validate_eval_context_length

    # Zero MODEL_SPECS entries may cite max_position_embeddings as training_context_source
    for mid, spec in MODEL_SPECS.items():
        assert "max_position_embeddings" not in spec.training_context_source.lower(), (
            f"{mid} must not source training_context_length from max_position_embeddings"
        )
        assert spec.eval_max_length <= spec.training_context_length

    # SmolLM2-135M (2048) vs separate SmolLM2-135M-8k (8192)
    assert "HuggingFaceTB/SmolLM2-135M" in FILTER_TOKENIZER_IDS
    assert "HuggingFaceTB/SmolLM2-135M-8k" not in FILTER_TOKENIZER_IDS
    assert MODEL_SPECS["HuggingFaceTB/SmolLM2-135M"].training_context_length == 2048
    assert MODEL_SPECS["HuggingFaceTB/SmolLM2-135M-8k"].training_context_length == 8192
    assert MODEL_SPECS["HuggingFaceTB/SmolLM2-135M-8k"].eval_max_length == 8192

    # Long-context guard enforces documented training length
    validate_eval_context_length("HuggingFaceTB/SmolLM2-135M", 2048)
    with pytest.raises(ValueError, match="training_context_length=2048"):
        validate_eval_context_length("HuggingFaceTB/SmolLM2-135M", 4096)
    validate_eval_context_length("HuggingFaceTB/SmolLM2-135M-8k", 4096)
    validate_eval_context_length("HuggingFaceTB/SmolLM2-135M-8k", 8192)
    with pytest.raises(ValueError, match="training_context_length=8192"):
        validate_eval_context_length("HuggingFaceTB/SmolLM2-135M-8k", 16384)

    # OLMo-2 main condition is TEXT with primary-source citations
    olmo2 = MODEL_SPECS["allenai/OLMo-2-0425-1B"]
    assert olmo2.main_first_token == "TEXT"
    assert olmo2.training_context_length == 4096
    assert "OLMo2-1B-stage2-seed42.yaml" in olmo2.first_token_source


def test_configurable_decision_rules_override_verdicts(tmp_path) -> None:
    """PREREG_CHANGES PRC-05: S1, S2, S3, H2-bimodality, and D1 rules are configurable via JSON."""
    import json
    import sys
    from pathlib import Path

    from sdpa_dynamics.stats import (
        DecisionRuleConfig,
        H2BimodalityRuleConfig,
        check_h2_bimodality,
        load_decision_rules,
    )

    # Default rules load cleanly
    defaults = load_decision_rules(None)
    assert isinstance(defaults, DecisionRuleConfig)
    assert defaults.status == "configurable_pending_freeze"
    assert defaults.s1.sink_mass_threshold == pytest.approx(0.3)
    assert defaults.s2.d4_excess_falsified_max == pytest.approx(-0.15)
    assert defaults.s3.weak_sink_threshold == pytest.approx(0.1)
    assert defaults.h2_bimodality.sarle_bc_threshold == pytest.approx(5.0 / 9.0)
    assert defaults.d1.v_thresh == pytest.approx(0.7)
    assert defaults.d1.s_thresh == pytest.approx(0.3)

    # Custom JSON override updates all five sections
    cfg_path = tmp_path / "custom_rules.json"
    cfg_path.write_text(
        json.dumps(
            {
                "s1": {"sink_mass_threshold": 0.4, "nop_value_ratio_threshold": 0.65},
                "s2": {"d4_excess_falsified_max": -0.20, "secondary_sink_topk": 10},
                "s3": {"weak_sink_threshold": 0.15, "route_dominance_ratio": 0.6},
                "h2_bimodality": {"sarle_bc_threshold": 0.65, "min_mode_separation_ln_c": 1.5},
                "d1": {"v_thresh": 0.60, "s_thresh": 0.25, "falsifier_max_violator_frac": 0.10},
                "status": "frozen_for_gpu",
            }
        ),
        encoding="utf-8",
    )
    loaded = load_decision_rules(cfg_path)
    assert loaded.status == "frozen_for_gpu"
    assert loaded.s1.sink_mass_threshold == pytest.approx(0.4)
    assert loaded.s1.nop_value_ratio_threshold == pytest.approx(0.65)
    assert loaded.s2.d4_excess_falsified_max == pytest.approx(-0.20)
    assert loaded.s2.secondary_sink_topk == 10
    assert loaded.s3.weak_sink_threshold == pytest.approx(0.15)
    assert loaded.s3.route_dominance_ratio == pytest.approx(0.6)
    assert loaded.h2_bimodality.sarle_bc_threshold == pytest.approx(0.65)
    assert loaded.h2_bimodality.min_mode_separation_ln_c == pytest.approx(1.5)
    assert loaded.d1.v_thresh == pytest.approx(0.60)
    assert loaded.d1.s_thresh == pytest.approx(0.25)

    # H2 bimodality detection: unimodal vs clearly bimodal + configurable threshold sensitivity
    rng = np.random.default_rng(7)
    unimodal = rng.normal(0.0, 0.2, size=80)
    bimodal = np.concatenate([rng.normal(-2.0, 0.15, size=40), rng.normal(2.0, 0.15, size=40)])
    assert check_h2_bimodality(unimodal, defaults.h2_bimodality)["is_bimodal"] is False
    assert check_h2_bimodality(bimodal, defaults.h2_bimodality)["is_bimodal"] is True
    # Raising min_mode_separation_ln_c above actual peak separation flips bimodal -> False
    strict_h2 = H2BimodalityRuleConfig(min_mode_separation_ln_c=10.0)
    assert check_h2_bimodality(bimodal, strict_h2)["is_bimodal"] is False

    # D1 configurable thresholds flip verdict dynamically
    exp_dir = str(Path(__file__).resolve().parents[2] / "experiments")
    if exp_dir not in sys.path:
        sys.path.insert(0, exp_dir)
    from run_e3 import _compute_d1_lags

    steps = [0, 100, 200, 300]
    # 8 sink heads: rho_V drops to 0.65 at step 100, sink crosses 0.35 at step 200
    sink_traj = np.tile(np.array([[0.05], [0.10], [0.35], [0.45]]), (1, 8))
    rho_v_traj = np.tile(np.array([[1.00], [0.65], [0.62], [0.62]]), (1, 8))
    # Under default (v_thresh=0.7, s_thresh=0.3): rho_V crossed at step 100 < step 200 -> supported
    res_default = _compute_d1_lags(steps, sink_traj, rho_v_traj, v_thresh=0.7, s_thresh=0.3)
    assert res_default["d1_supported"] is True
    assert res_default["d1_falsified"] is False
    # Under stricter v_thresh=0.55: rho_V never drops below 0.55 while sink crosses 0.3 -> falsified
    res_strict = _compute_d1_lags(steps, sink_traj, rho_v_traj, v_thresh=0.55, s_thresh=0.3)
    assert res_strict["d1_falsified"] is True
    assert res_strict["d1_supported"] is False

