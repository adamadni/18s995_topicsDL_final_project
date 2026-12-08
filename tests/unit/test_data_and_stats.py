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
        "openai-community/gpt2",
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


def test_model_specs_no_max_pos_embeddings_single_smollm2_shas_and_w6() -> None:
    """P2/P3/P4/P12/W6 & PROJECT_SCOPE §2-3: 4 v6 tokenizers, single SmolLM2-135M, pinned 40-char SHAs, P12 guard."""
    import re
    from sdpa_dynamics.data import (
        FILTER_TOKENIZER_IDS,
        PYTHIA_E3_MAIN_STEPS,
        PYTHIA_E3_REPLICATION_STEPS,
        get_model_spec,
        resolve_pinned_revision,
        validate_eval_context_length,
    )

    # Zero MODEL_SPECS entries may cite max_position_embeddings as training_context_source
    for mid, spec in MODEL_SPECS.items():
        assert "max_position_embeddings" not in spec.training_context_source.lower(), (
            f"{mid} must not source training_context_length from max_position_embeddings"
        )
        assert spec.eval_max_length <= spec.training_context_length
        assert re.fullmatch(r"[0-9a-f]{40}", spec.commit_sha), f"{mid} missing 40-char commit_sha"

    # Exactly 4 v6 filter tokenizers (no OLMo-2, no SmolLM2-135M-8k)
    assert len(FILTER_TOKENIZER_IDS) == 4
    assert set(FILTER_TOKENIZER_IDS) == {
        "EleutherAI/pythia-160m",
        "HuggingFaceTB/SmolLM2-135M",
        "marin-community/delphi-2e19-157Mparams-25.8Btokens",
        "openai-community/gpt2",
    }

    # P4: Single SmolLM2-135M entry capped at 2048; alias resolves back to it
    assert "HuggingFaceTB/SmolLM2-135M-8k" not in MODEL_SPECS
    assert MODEL_SPECS["HuggingFaceTB/SmolLM2-135M"].training_context_length == 2048
    assert MODEL_SPECS["HuggingFaceTB/SmolLM2-135M"].eval_max_length == 2048
    assert get_model_spec("HuggingFaceTB/SmolLM2-135M-8k").model_id == "HuggingFaceTB/SmolLM2-135M"
    assert get_model_spec("gpt2").model_id == "openai-community/gpt2"

    # Distinct weight hashes across every registered model (no duplicate model weights)
    weights = [sp.weight_sha256 for sp in MODEL_SPECS.values() if sp.weight_sha256]
    assert len(weights) == len(MODEL_SPECS)
    assert len(set(weights)) == len(MODEL_SPECS)

    # W6: Every Pythia size cites its own .yml file & README all-sizes statement
    for mid, yml in (
        ("EleutherAI/pythia-70m", "pythia-70m.yml"),
        ("EleutherAI/pythia-160m", "pythia-160m.yml"),
        ("EleutherAI/pythia-410m", "pythia-410m.yml"),
    ):
        src = MODEL_SPECS[mid].training_context_source
        assert yml in src
        assert "README" in src

    # P12: Context guard enforces unknown model error + both training and eval caps
    with pytest.raises(KeyError):
        validate_eval_context_length("unknown/nonexistent-model", 512)
    validate_eval_context_length("HuggingFaceTB/SmolLM2-135M", 2048)
    with pytest.raises(ValueError):
        validate_eval_context_length("HuggingFaceTB/SmolLM2-135M", 2049)
    validate_eval_context_length("marin-community/delphi-2e19-157Mparams-25.8Btokens", 2048)
    with pytest.raises(ValueError, match="eval_max_length=2048"):
        validate_eval_context_length("marin-community/delphi-2e19-157Mparams-25.8Btokens", 2049)

    # OLMo-2 Owner Call #1: E2-E4 main condition TEXT, Phase 0 inclusion condition BOS noted
    olmo2 = MODEL_SPECS["allenai/OLMo-2-0425-1B"]
    assert olmo2.main_first_token == "TEXT"
    assert olmo2.training_context_length == 4096
    assert "OLMo2-1B-stage2-seed42.yaml" in olmo2.first_token_source

    # P3: All E3 checkpoints and forensic steps resolve to 40-char SHAs; unknown raises
    assert len(PYTHIA_E3_MAIN_STEPS) == 21
    assert len(PYTHIA_E3_REPLICATION_STEPS) == 10
    for step in PYTHIA_E3_MAIN_STEPS:
        sha = resolve_pinned_revision("EleutherAI/pythia-160m", f"step{step}")
        assert re.fullmatch(r"[0-9a-f]{40}", sha)
    for mid in ("EleutherAI/pythia-70m", "EleutherAI/pythia-410m", "EleutherAI/pythia-160m-seed1", "EleutherAI/pythia-160m-seed2"):
        for step in PYTHIA_E3_REPLICATION_STEPS:
            sha = resolve_pinned_revision(mid, f"step{step}")
            assert re.fullmatch(r"[0-9a-f]{40}", sha)
    for step in (0, 1000, 10000, 50000, 143000):
        sha = resolve_pinned_revision("EleutherAI/pythia-70m", f"step{step}")
        assert re.fullmatch(r"[0-9a-f]{40}", sha)
    with pytest.raises(KeyError):
        resolve_pinned_revision("EleutherAI/pythia-160m", "step9999999")
    with pytest.raises(KeyError):
        resolve_pinned_revision("unknown/model", "main")


def test_p2_multibyte_utf8_prefilter_not_falsely_rejected() -> None:
    """P2: 60 multi-byte UTF-8 chars (120 bytes) with 120 byte-BPE tokens passes min_tokens=100."""
    class _ByteTok:
        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return [3 + (b % 200) for b in text.encode("utf-8")]

    records = [
        {"source_line": 0, "text": "x" * 99, "meta": {"pile_set_name": "Pile-CC"}},     # 99 UTF-8 bytes -> pre-skipped
        {"source_line": 1, "text": "é" * 60, "meta": {"pile_set_name": "Pile-CC"}},     # 60 chars, 120 UTF-8 bytes -> MUST pass!
        {"source_line": 2, "text": "a" * 120, "meta": {"pile_set_name": "Wikipedia"}},  # held-out
        {"source_line": 3, "text": "b" * 120, "meta": {"pile_set_name": "Github"}},     # code
    ]
    selected = filter_documents_cross_tokenizer(
        records,
        tokenizers={"ByteTok": _ByteTok()},
        n_natural_main=1,
        n_natural_held_out=1,
        n_code=1,
        min_tokens=100,
    )
    assert [d["source_line"] for d in selected] == [1, 2, 3]
    assert len(selected[0]["sha256"]) == 64


def test_aligned_v6_decision_rules_and_g4_d1_same_drop_control(tmp_path) -> None:
    """PROJECT_SCOPE §5 & G4: clean HeadClassDisplay/H2/H3/D1/D4 config and D1 non-sink same-drop falsifier."""
    import json
    from sdpa_dynamics.stats import (
        DecisionRuleConfig,
        evaluate_d1_lags,
        load_decision_rules,
    )

    defaults = load_decision_rules(None)
    assert isinstance(defaults, DecisionRuleConfig)
    assert defaults.status == "v6_core_scope"
    for removed_attr in ("s1", "s2", "s3", "h2_bimodality"):
        assert not hasattr(defaults, removed_attr)
    assert defaults.head_display.sink_mass_threshold == pytest.approx(0.3)
    assert defaults.h2.final_factor_of_c1 == pytest.approx(2.0)
    assert defaults.h3.weak_sink_threshold == pytest.approx(0.1)
    assert defaults.d1.non_sink_relative_share_limit == pytest.approx(0.5)
    assert defaults.d4.excess_falsified_ci_high_max == pytest.approx(-0.15)

    cfg_path = tmp_path / "custom_rules.json"
    cfg_path.write_text(
        json.dumps(
            {
                "head_display": {"sink_mass_threshold": 0.4, "nop_value_ratio_threshold": 0.65},
                "h2": {"final_factor_of_c1": 2.5},
                "h3": {"weak_sink_threshold": 0.15},
                "d1": {"v_thresh": 0.60, "s_thresh": 0.25, "non_sink_relative_share_limit": 0.4},
                "d4": {"excess_falsified_ci_high_max": -0.20, "secondary_sink_topk": 10},
                "status": "frozen_for_gpu",
            }
        ),
        encoding="utf-8",
    )
    loaded = load_decision_rules(cfg_path)
    assert loaded.status == "frozen_for_gpu"
    assert loaded.head_display.sink_mass_threshold == pytest.approx(0.4)
    assert loaded.h2.final_factor_of_c1 == pytest.approx(2.5)
    assert loaded.h3.weak_sink_threshold == pytest.approx(0.15)
    assert loaded.d1.v_thresh == pytest.approx(0.60)
    assert loaded.d1.non_sink_relative_share_limit == pytest.approx(0.4)
    assert loaded.d4.secondary_sink_topk == 10

    steps = [0, 100, 200, 300]
    # 8 sink heads: rho_V drops to 0.65 at step 100, sink crosses 0.35 at step 200 (lag = +100)
    # 8 non-sink heads stay at rho_V = 0.90 (no drop)
    sink_traj = np.hstack([
        np.tile(np.array([[0.05], [0.10], [0.35], [0.45]]), (1, 8)),
        np.tile(np.array([[0.05], [0.05], [0.05], [0.05]]), (1, 8)),
    ])
    rho_v_clean = np.hstack([
        np.tile(np.array([[1.00], [0.65], [0.62], [0.62]]), (1, 8)),
        np.tile(np.array([[1.00], [0.95], [0.92], [0.90]]), (1, 8)),
    ])
    res_ok = evaluate_d1_lags(steps, sink_traj, rho_v_clean, v_thresh=0.7, s_thresh=0.3)
    assert res_ok["d1_supported"] is True
    assert res_ok["d1_falsified"] is False
    assert res_ok["non_sink_same_drop"] is False

    # Stricter v_thresh=0.55: rho_V never drops below 0.55 while sink crosses 0.3 -> falsified
    res_strict = evaluate_d1_lags(steps, sink_traj, rho_v_clean, v_thresh=0.55, s_thresh=0.3)
    assert res_strict["d1_falsified"] is True
    assert res_strict["d1_supported"] is False

    # G4 non-sink "same drop" control: 4/8 non-sink heads (50% >= 0.5 * 100% sink drop) end < 0.7 -> falsified
    rho_v_same_drop = rho_v_clean.copy()
    rho_v_same_drop[-1, 8:12] = 0.60
    res_same = evaluate_d1_lags(steps, sink_traj, rho_v_same_drop, v_thresh=0.7, s_thresh=0.3)
    assert res_same["frac_sink_final_v_drop"] == pytest.approx(1.0)
    assert res_same["frac_non_sink_final_v_drop"] == pytest.approx(0.5)
    assert res_same["non_sink_same_drop"] is True
    assert res_same["d1_falsified"] is True
    assert res_same["d1_supported"] is False

    # 3/8 non-sink heads (37.5% < 50%) end < 0.7 -> does NOT trigger same-drop falsifier
    rho_v_sub = rho_v_clean.copy()
    rho_v_sub[-1, 8:11] = 0.60
    res_sub = evaluate_d1_lags(steps, sink_traj, rho_v_sub, v_thresh=0.7, s_thresh=0.3)
    assert res_sub["non_sink_same_drop"] is False
    assert res_sub["d1_supported"] is True


def test_d1_same_drop_zero_sink_share_triggers_when_nonsink_nonzero() -> None:
    """D1 same-drop control triggers when sink drop share is 0 and non-sink drop share > 0."""
    from sdpa_dynamics.stats import evaluate_d1_lags

    steps = [0, 100, 200, 300]
    sink_traj = np.hstack([
        np.tile(np.array([[0.05], [0.10], [0.35], [0.45]]), (1, 8)),
        np.tile(np.array([[0.05], [0.05], [0.05], [0.05]]), (1, 8)),
    ])
    rho_v = np.hstack([
        np.tile(np.array([[1.00], [0.90], [0.85], [0.85]]), (1, 8)),
        np.tile(np.array([[1.00], [0.95], [0.90], [0.90]]), (1, 6)),
        np.tile(np.array([[1.00], [0.80], [0.68], [0.60]]), (1, 2)),
    ])
    res = evaluate_d1_lags(steps, sink_traj, rho_v, v_thresh=0.7, s_thresh=0.3)
    assert res["frac_sink_final_v_drop"] == pytest.approx(0.0)
    assert res["frac_non_sink_final_v_drop"] == pytest.approx(0.25)
    assert res["non_sink_same_drop"] is True
    assert res["d1_falsified"] is True
    assert res["d1_supported"] is False

    # If non-sink drop share is also 0.0, same-drop control does NOT trigger
    rho_v_zero = rho_v.copy()
    rho_v_zero[-1, 14:16] = 0.85
    res_zero = evaluate_d1_lags(steps, sink_traj, rho_v_zero, v_thresh=0.7, s_thresh=0.3)
    assert res_zero["frac_sink_final_v_drop"] == pytest.approx(0.0)
    assert res_zero["frac_non_sink_final_v_drop"] == pytest.approx(0.0)
    assert res_zero["non_sink_same_drop"] is False


def test_e3_checkpoint_lists_exact_contents_and_pinned_shas() -> None:
    """Verify exact step contents of the 21/10/8 Pythia E3 checkpoint lists and pinned SHA resolution."""
    from sdpa_dynamics.data import (
        PYTHIA_E3_DYNAMIC_STEPS,
        PYTHIA_E3_MAIN_STEPS,
        PYTHIA_E3_REPLICATION_STEPS,
        resolve_pinned_revision,
    )

    assert PYTHIA_E3_MAIN_STEPS == (
        0, 16, 64, 128, 256, 512,
        1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000, 10000,
        16000, 32000, 64000, 100000, 143000,
    )
    assert len(PYTHIA_E3_MAIN_STEPS) == 21
    assert PYTHIA_E3_REPLICATION_STEPS == (
        0, 512, 1000, 2000, 4000, 8000, 16000, 32000, 64000, 143000,
    )
    assert len(PYTHIA_E3_REPLICATION_STEPS) == 10
    assert PYTHIA_E3_DYNAMIC_STEPS == (
        0, 512, 1000, 2000, 4000, 8000, 32000, 143000,
    )
    assert len(PYTHIA_E3_DYNAMIC_STEPS) == 8

    for step in PYTHIA_E3_MAIN_STEPS:
        sha = resolve_pinned_revision("EleutherAI/pythia-160m", f"step{step}")
        assert len(sha) == 40
    for model_id in (
        "EleutherAI/pythia-70m",
        "EleutherAI/pythia-160m-seed1",
        "EleutherAI/pythia-160m-seed2",
        "EleutherAI/pythia-410m",
    ):
        for step in PYTHIA_E3_REPLICATION_STEPS:
            sha = resolve_pinned_revision(model_id, f"step{step}")
            assert len(sha) == 40
    for step in PYTHIA_E3_DYNAMIC_STEPS:
        assert step in PYTHIA_E3_MAIN_STEPS
        sha = resolve_pinned_revision("EleutherAI/pythia-160m", f"step{step}")
        assert len(sha) == 40


def test_real_four_tokenizers_tokens_le_utf8_bytes() -> None:
    """Verify byte-level pre-filter invariant len(tokens) <= len(utf8_bytes) on all 4 FILTER_TOKENIZER_IDS."""
    from transformers import AutoTokenizer
    from sdpa_dynamics.data import (
        FILTER_TOKENIZER_IDS,
        _encode_no_special,
        resolve_pinned_revision,
    )

    samples = [
        "",
        "Hello world",
        "The quick brown fox jumps over the lazy dog.\n",
        "def f(x):\n    return [i * 2 for i in range(x) if i % 3 == 0]\n",
        "Café naïve résumé — α + β → ∞; 日本語テスト; 🚀🔥✨",
        "   \t\n  1234567890 !@#$%^&*()_+ ",
    ]
    assert len(FILTER_TOKENIZER_IDS) == 4
    for model_id in FILTER_TOKENIZER_IDS:
        rev = resolve_pinned_revision(model_id, "main")
        tok = AutoTokenizer.from_pretrained(model_id, revision=rev, local_files_only=True)
        for text in samples:
            n_bytes = len(text.encode("utf-8"))
            n_toks = len(_encode_no_special(tok, text))
            assert n_toks <= n_bytes, (
                f"{model_id} produced {n_toks} tokens > {n_bytes} UTF-8 bytes for {text!r}"
            )

