"""Phase 0 Gate Runner (Aligned v6 Core Scope + PREREG_CHANGES updates).

Executes all pre-registered Phase 0 checks and writes ``results/phase0/gates.json``
(at pilot tier; non-pilot tiers write ``results/phase0/gates_<tier>.json``; never overwrites
without ``--overwrite``; raw measurements are recorded before pass/fail evaluation):
1. Forensic breakdown of the pilot's ``beta_eff_std = 4930`` (reading exact checkpoint from
   ``results/open_weights/summary.json``, all 5 prompts from ``PROMPT_CORPUS``, and
   ``max_length_small``/``prepend_bos`` from ``exp2a_pythia_vs_marin.json``) + Pythia-70M
   content-key logit spread/gap re-derivation across pinned checkpoints.
2. Gate G0 on ``EleutherAI/pythia-160m`` and ``HuggingFaceTB/SmolLM2-135M`` (32 pilot main
   natural Pile-test docs, length 512, uncapped rows i >= 16, TEXT & BOS, fp32):
   all F1–F8 checks + 4 pre-registered numeric checks (all layers + Layer 0 separately).
3. Marin Delphi audit (``q_norm``/``k_norm`` execution, learnable gains G_rms & B_l sanity
   bound, position-independent ``rotary_emb.inv_freq`` vs Llama-3 formula) + 32-doc G0 run
   (BOS main & TEXT secondary) + pre-registered criterion (c) role classification.
4. Matched first-8-doc OLMo-2 diagnostic (``allenai/OLMo-2-0425-1B``, fp32, in a fresh
   subprocess while the parent holds no loaded model, length 512, BOS matched inclusion
   bracket with TEXT alongside, >= 512-token & finite-logits assertions, descriptive check).
5. Gate G1 on ``EleutherAI/pythia-160m`` (32 pilot main natural docs + 32 held-out natural
   docs, length 512, 128 probe rows, pre-final-LN block-11, TEXT primary + BOS alongside):
   **uncentered rank(c = 4) - rank(c = 0.25)** decides G1; centered rank diff and 5-point
   OLS slopes are logged as non-deciding diagnostics only.
"""

from __future__ import annotations

import argparse
import gc
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT / "experiments") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "experiments"))

G1_C_GRID: tuple[float, ...] = (0.25, 0.5, 1.0, 2.0, 4.0)


def evaluate_g1_verdict(g1_raw: dict[str, Any]) -> dict[str, Any]:
    """Evaluate Gate G1 strictly from aligned v6 uncentered rank(c=4) - rank(c=0.25).

    Centered rank diff and 5-point OLS slopes are diagnostics only and never decide G1.
    """
    text_delta = g1_raw["TEXT"]["uncentered_delta_c4_minus_c025"]
    bos_delta = g1_raw["BOS"]["uncentered_delta_c4_minus_c025"]

    text_defined = bool(
        text_delta.get("defined")
        and text_delta.get("ci_low") is not None
        and text_delta.get("ci_high") is not None
    )
    bos_defined = bool(
        bos_delta.get("defined")
        and bos_delta.get("ci_low") is not None
        and bos_delta.get("ci_high") is not None
    )

    g1_text_pass = bool(text_defined and float(text_delta["ci_low"]) > 0.0)
    g1_bos_pass = bool(bos_defined and float(bos_delta["ci_low"]) > 0.0)
    g1_bos_reversal = bool(bos_defined and float(bos_delta["ci_high"]) < 0.0)
    g1_bos_inconclusive = bool(
        bos_defined and float(bos_delta["ci_low"]) <= 0.0 <= float(bos_delta["ci_high"])
    )
    g1_text_undefined = bool(not text_defined)
    g1_bos_undefined = bool(not bos_defined)

    if g1_text_undefined:
        g1_branch = "text_undefined"
        recommended_gpu_runbook = "TEXT G1 interval is undefined; stop and review before running E1-E4."
    elif not g1_text_pass:
        g1_branch = "fail_in_text_use_route_only"
        recommended_gpu_runbook = (
            "TEXT G1 interval includes or lies below 0: use --route-only "
            "(skip E2b grid; run I3/I4 route decomposition, E2a, E3 static pass, and E4)."
        )
    elif g1_bos_undefined:
        g1_branch = "bos_undefined_halt_or_review"
        recommended_gpu_runbook = "TEXT passed but BOS G1 interval is undefined; halt for review."
    elif g1_bos_reversal:
        g1_branch = "bos_reversal_halt_owner_decision"
        recommended_gpu_runbook = (
            "TEXT passed but BOS reversed (ci_high < 0); halt without choosing a branch; owner decides."
        )
    else:
        g1_branch = "pass_full_gpu_grid"
        recommended_gpu_runbook = (
            "G0 & G1 pass (Tier A + optional Tier B runbook authorized after owner writes 'scope frozen')."
        )

    return {
        "G1_decision_metric": "uncentered_erank_delta_c4_minus_c025",
        "G1_text_pass": g1_text_pass,
        "G1_text_undefined": g1_text_undefined,
        "G1_bos_pass": g1_bos_pass,
        "G1_bos_reversal": g1_bos_reversal,
        "G1_bos_inconclusive": g1_bos_inconclusive,
        "G1_bos_undefined": g1_bos_undefined,
        "G1_branch": g1_branch,
        "recommended_gpu_runbook": recommended_gpu_runbook,
    }


def _write_raw_then_evaluate_verdicts(
    out_path: Path,
    results: dict[str, Any],
    g0_models: list[str] | tuple[str, ...],
) -> dict[str, Any]:
    """Write RAW measurements to disk BEFORE evaluating final Gate G0/G1 verdicts."""
    from _v2_common import utc_now_iso, write_json_atomic

    results["raw_written_at_utc"] = utc_now_iso()
    write_json_atomic(out_path, results)

    g0_raw = results["gate_G0_raw"]
    g0_pass = all(
        g0_raw[m]["f1_to_f8"]["all_f1_to_f8_pass"]
        and g0_raw[m]["conditions"]["TEXT"]["all_layers"]["checks"]["all_numeric_checks_pass"]
        and g0_raw[m]["conditions"]["BOS"]["all_layers"]["checks"]["all_numeric_checks_pass"]
        for m in g0_models
    )
    g1_verdict = evaluate_g1_verdict(results["gate_G1_raw"])

    results["verdicts_evaluated_at_utc"] = utc_now_iso()
    results["verdicts"] = {
        "G0_pass": bool(g0_pass),
        **g1_verdict,
        "marin_role": results["marin_audit"]["role_classification"]["assigned_role"],
        "marin_stop_trigger": results["marin_audit"]["role_classification"]["stop_trigger_contradicts_labels"],
        "olmo2_included": results.get("olmo2_diagnostic", {}).get("include_olmo2_in_e2_to_e4", False),
    }
    write_json_atomic(out_path, results)
    return results


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Aligned v6 Phase 0 checks and Gates G0 & G1.")
    parser.add_argument("--tier", choices=("smoke", "pilot"), default="pilot")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--manifest-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/phase0"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-olmo2", action="store_true", help="Skip 1B OLMo-2 diagnostic (smoke tests only).")
    parser.add_argument("--skip-forensic-4930", action="store_true", help="Skip Pythia-70M pilot forensic trace.")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true", help="Allow overwriting existing gates JSON output.")
    parser.add_argument(
        "--_olmo2-worker",
        nargs=2,
        metavar=("IN_JSON", "OUT_JSON"),
        default=None,
        help=argparse.SUPPRESS,
    )
    return parser.parse_args(argv)


def _count_module_hooks(module: Any) -> int:
    total = 0
    for m in module.modules():
        total += len(getattr(m, "_forward_hooks", {}))
        total += len(getattr(m, "_forward_pre_hooks", {}))
        total += len(getattr(m, "_backward_hooks", {}))
    return int(total)


def _run_f1_to_f8_live_checks(
    model_id: str,
    prep_bos: Any,
    prep_text: Any,
    device: Any,
) -> dict[str, Any]:
    """Run live F1, F2 (kernel-matched SDPA & eager + post-exit restoration), F3, F4, F5, F6, F7, F8 checks."""
    import numpy as np
    import torch
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    from sdpa_dynamics.metrics import compute_probe_clustering
    from sdpa_dynamics.probe_hf import (
        HFProbeHarness,
        ProbeIntervention,
        assert_model_float32,
        load_hf_model_fp32,
    )
    from sdpa_dynamics.stats import spearman_exact_or_perm

    def _is_strict_fp32(mod: Any) -> bool:
        try:
            assert_model_float32(mod)
            return True
        except TypeError:
            return False

    # Use 1 short prefix (len=160) for fast exact kernel parity checks
    short_len = min(160, int(prep_text.input_ids.shape[1]))
    short_prep = type(prep_text)(
        input_ids=prep_text.input_ids[:1, :short_len].clone(),
        first_token_condition=prep_text.first_token_condition,
        first_token_ids=prep_text.first_token_ids[:1],
        probe_start=short_len - 128,
        probe_end=short_len,
        probe_len=128,
        doc_ids=prep_text.doc_ids[:1],
        source_lines=prep_text.source_lines[:1],
        domain=prep_text.domain,
    )

    # F2a: Kernel-matched eager vs stock eager + post-exit state restoration
    model_eager, _ = load_hf_model_fp32(model_id, attn_implementation="eager")
    model_eager = model_eager.to(device)
    f8_eager_ok = _is_strict_fp32(model_eager)
    with torch.no_grad():
        stock_eager_out = model_eager(
            input_ids=short_prep.input_ids.to(device), output_attentions=True, use_cache=False
        )
        stock_eager_logits = stock_eager_out.logits.detach().cpu().float()
        stock_eager_attn0 = stock_eager_out.attentions[0].detach().cpu().float()

    keys_before = set(ALL_ATTENTION_FUNCTIONS.keys())
    impl_before = model_eager.config._attn_implementation
    hooks_before_eager = _count_module_hooks(model_eager)
    harness_eager = HFProbeHarness(model_eager, device=device)
    hook_eager = harness_eager.run_pass(
        short_prep,
        intervention=ProbeIntervention(mode="none", c=1.0, use_fast_path=False),
        collect_attn_stats=False,
        compute_ov_ratios=False,
        capture_probe_residuals=True,
        capture_all_layer_residuals=False,
        return_logits=True,
        capture_layer0_debug=True,
    )
    keys_after = set(ALL_ATTENTION_FUNCTIONS.keys())
    impl_after = model_eager.config._attn_implementation
    hooks_after_eager = _count_module_hooks(model_eager)
    with torch.no_grad():
        post_exit_logits = model_eager(
            input_ids=short_prep.input_ids.to(device), use_cache=False
        ).logits.detach().cpu().float()

    f2_eager_diff = float(torch.max(torch.abs(hook_eager["logits"] - stock_eager_logits)).item())
    f2_post_exit_diff = float(torch.max(torch.abs(post_exit_logits - stock_eager_logits)).item())

    # F1: softmax of extracted pre-mask raw logits matches stock eager attention to < 1e-4
    raw_z0 = hook_eager["layer0_debug"]["raw_logits"]
    T0 = raw_z0.shape[-1]
    cmask = torch.triu(torch.full((T0, T0), float("-inf"), dtype=torch.float32), diagonal=1)
    rebuilt_attn0 = torch.softmax(raw_z0 + cmask, dim=-1)
    f1_attn_diff = float(torch.max(torch.abs(rebuilt_attn0 - stock_eager_attn0)).item())

    # F3: layer-0 extracted logits at c=2 are exactly 2x baseline
    hook_c2 = harness_eager.run_pass(
        short_prep,
        intervention=ProbeIntervention(mode="I1", c=2.0, use_fast_path=False),
        collect_attn_stats=False,
        compute_ov_ratios=False,
        capture_probe_residuals=False,
        capture_layer0_debug=True,
    )
    raw_z0_c2 = hook_c2["layer0_debug"]["raw_logits"]
    hooks_after_c2 = _count_module_hooks(model_eager)
    f3_rel_err = float(
        (torch.max(torch.abs(raw_z0_c2 - 2.0 * raw_z0)) / torch.max(torch.abs(2.0 * raw_z0)).clamp(min=1e-8)).item()
    )

    # F7: 128 probe rows enforced
    last_l = harness_eager.n_layers - 1
    cl_check = compute_probe_clustering(
        hook_eager["probe_residuals"][last_l],
        hook_eager["pos0_residuals"][last_l],
        expected_rows=128,
    )
    f7_rows_ok = bool(cl_check["n_probe_rows"] == 128)

    del harness_eager, model_eager, stock_eager_out, stock_eager_logits, stock_eager_attn0
    gc.collect()

    # F2b: Kernel-matched SDPA fast path vs stock sdpa
    model_sdpa, _ = load_hf_model_fp32(model_id, attn_implementation="sdpa")
    model_sdpa = model_sdpa.to(device)
    f8_sdpa_ok = _is_strict_fp32(model_sdpa)
    with torch.no_grad():
        stock_sdpa_logits = model_sdpa(
            input_ids=short_prep.input_ids.to(device), use_cache=False
        ).logits.detach().cpu().float()
    keys_sdpa_before = set(ALL_ATTENTION_FUNCTIONS.keys())
    impl_sdpa_before = model_sdpa.config._attn_implementation
    hooks_before_sdpa = _count_module_hooks(model_sdpa)
    harness_sdpa = HFProbeHarness(model_sdpa, device=device)
    hook_sdpa = harness_sdpa.run_pass(
        short_prep,
        intervention=ProbeIntervention(mode="none", c=1.0, use_fast_path=True),
        collect_attn_stats=False,
        compute_ov_ratios=False,
        capture_probe_residuals=False,
        return_logits=True,
    )
    keys_sdpa_after = set(ALL_ATTENTION_FUNCTIONS.keys())
    impl_sdpa_after = model_sdpa.config._attn_implementation
    hooks_after_sdpa = _count_module_hooks(model_sdpa)
    f2_sdpa_diff = float(torch.max(torch.abs(hook_sdpa["logits"] - stock_sdpa_logits)).item())
    del harness_sdpa, model_sdpa, stock_sdpa_logits
    gc.collect()

    # F4: Exact 5-point monotone Spearman returns p = 2/120
    f4_res = spearman_exact_or_perm([1, 2, 3, 4, 5], [10, 20, 30, 40, 50])
    f4_ok = bool(abs(f4_res["p_value"] - (2.0 / 120.0)) < 1e-9 and f4_res["descriptive_only"])

    # F5: Explicit BOS vs TEXT first-token IDs logged, invariant on BOS, & distinct from TEXT
    f5_ok = bool(
        len(prep_bos.first_token_ids) > 0
        and len(set(prep_bos.first_token_ids)) == 1
        and len(prep_text.first_token_ids) == len(prep_bos.first_token_ids)
        and prep_bos.first_token_ids[0] not in set(prep_text.first_token_ids)
    )

    # F6: Held-out global mean centering has ~0 cosine bias on isotropic random vectors
    rng = np.random.default_rng(42)
    m_rows, d_dim = 128, 64
    x_rand = rng.normal(size=(32, m_rows, d_dim))
    x_ho = rng.normal(size=(32, m_rows, d_dim))
    gmean = x_ho.mean(axis=(0, 1))
    cl_f6 = compute_probe_clustering(x_rand, np.zeros((32, d_dim)), global_mean=gmean, expected_rows=128)
    f6_ok = bool(abs(cl_f6["centered_cosine"]) < 0.01)

    leftover_hooks = int(
        (hooks_after_eager - hooks_before_eager)
        + (hooks_after_c2 - hooks_before_eager)
        + (hooks_after_sdpa - hooks_before_sdpa)
    )
    registry_clean = bool(
        keys_before == keys_after
        and impl_before == impl_after
        and keys_sdpa_before == keys_sdpa_after
        and impl_sdpa_before == impl_sdpa_after
        and leftover_hooks == 0
    )
    f2_ok = bool(
        f2_eager_diff < 1e-4
        and f2_sdpa_diff < 1e-4
        and f2_post_exit_diff < 1e-6
        and registry_clean
    )
    f8_ok = bool(f8_eager_ok and f8_sdpa_ok)

    all_pass = bool(
        f1_attn_diff < 1e-4
        and f2_ok
        and f3_rel_err < 1e-5
        and f4_ok
        and f5_ok
        and f6_ok
        and f7_rows_ok
        and f8_ok
    )
    return {
        "F1_attn_max_abs_diff": f1_attn_diff,
        "F1_pass": bool(f1_attn_diff < 1e-4),
        "F2_eager_max_abs_diff": f2_eager_diff,
        "F2_sdpa_max_abs_diff": f2_sdpa_diff,
        "F2_post_exit_diff": f2_post_exit_diff,
        "F2_leftover_hooks": leftover_hooks,
        "F2_impl_restored": bool(impl_before == impl_after and impl_sdpa_before == impl_sdpa_after),
        "F2_registry_clean": registry_clean,
        "F2_pass": f2_ok,
        "F3_layer0_c2_rel_err": f3_rel_err,
        "F3_pass": bool(f3_rel_err < 1e-5),
        "F4_5pt_p_value": f4_res["p_value"],
        "F4_pass": f4_ok,
        "F5_bos_token_id": prep_bos.first_token_ids[0],
        "F5_text_token_ids_sample": prep_text.first_token_ids[:5],
        "F5_pass": f5_ok,
        "F6_random_centered_cosine": cl_f6["centered_cosine"],
        "F6_pass": f6_ok,
        "F7_probe_rows": 128,
        "F7_pass": f7_rows_ok,
        "F8_fp32_enforced": f8_ok,
        "F8_pass": f8_ok,
        "all_f1_to_f8_pass": all_pass,
    }


def _evaluate_g0_on_pass(pass_out: dict[str, Any], seed: int = 42) -> dict[str, Any]:
    """Compute all G0 raw numbers (all layers + Layer 0 separately) and evaluate pre-registered rules."""
    import numpy as np

    from sdpa_dynamics.stats import spearman_exact_or_perm

    attn_stats = pass_out["attn_stats"]
    n_layers = len(attn_stats)
    n_heads = int(attn_stats[0]["logit_spread"].shape[1])

    def _summarize_layers(layer_indices: list[int]) -> dict[str, Any]:
        spreads_per_head: list[float] = []
        ents_per_head: list[float] = []
        gaps_per_head: list[float] = []
        sinks_per_head: list[float] = []
        inc_total = 0
        row_total = 0
        for l_i in layer_indices:
            st = attn_stats[l_i]
            inc_total += int(st["inconsistent_spread_entropy_count"].sum())
            row_total += int(st["total_row_count"].sum())
            for h_i in range(n_heads):
                spreads_per_head.append(float(st["logit_spread"][:, h_i].mean()))
                ents_per_head.append(float(st["content_entropy"][:, h_i].mean()))
                gaps_per_head.append(float(st["logit_gap"][:, h_i].mean()))
                sinks_per_head.append(float(st["sink_mass"][:, h_i].mean()))

        sp_arr = np.asarray(spreads_per_head, dtype=np.float64)
        en_arr = np.asarray(ents_per_head, dtype=np.float64)
        all_finite = bool(np.all(np.isfinite(sp_arr)) and np.all(np.isfinite(en_arr)))
        med_sp = float(np.median(sp_arr))
        p95_sp = float(np.percentile(sp_arr, 95))
        max_sp = float(np.max(sp_arr))
        inconsistent_share = float(inc_total / max(1, row_total))
        sp_corr = spearman_exact_or_perm(sp_arr, en_arr, n_perm=10000, seed=seed)

        c_median_ok = bool(all_finite and 0.5 <= med_sp <= 25.0)
        c_p95_ok = bool(all_finite and p95_sp < 50.0)
        c_consistency_ok = bool(inconsistent_share <= 0.01)
        c_mono_sanity_ok = bool(sp_corr["rho"] < 0.0 and sp_corr["p_value"] < 0.05)

        return {
            "n_heads": int(sp_arr.size),
            "all_finite": all_finite,
            "spread_median": med_sp,
            "spread_p95": p95_sp,
            "spread_max": max_sp,
            "spread_per_head": [float(v) for v in sp_arr],
            "gap_median": float(np.median(gaps_per_head)),
            "content_entropy_median": float(np.median(en_arr)),
            "sink_mass_mean": float(np.mean(sinks_per_head)),
            "inconsistent_row_pairs": int(inc_total),
            "total_row_pairs": int(row_total),
            "inconsistent_share": inconsistent_share,
            "spearman_spread_vs_entropy_sanity": sp_corr,
            "checks": {
                "spread_median_in_0_5_to_25": c_median_ok,
                "spread_p95_lt_50_finite": c_p95_ok,
                "spread_entropy_consistency_le_1pct": c_consistency_ok,
                "monotonicity_sanity_rho_lt_0_p_lt_005": c_mono_sanity_ok,
                "all_numeric_checks_pass": bool(c_median_ok and c_p95_ok and c_consistency_ok and c_mono_sanity_ok),
            },
        }

    all_layers_summary = _summarize_layers(list(range(n_layers)))
    layer0_summary = _summarize_layers([0])
    return {
        "all_layers": all_layers_summary,
        "layer0_only": layer0_summary,
        "ov_value_ratio_median": float(
            np.median(np.concatenate([r.mean(axis=0) for r in pass_out["ov_value_ratios"]]))
        ) if pass_out["ov_value_ratios"] else None,
    }


def _tokenize_pilot_prompt(
    tokenizer: Any,
    prompt: str,
    max_length: int,
    prepend_bos: bool,
) -> Any:
    """Inline replica of pilot prompt tokenization (identical to legacy _tokenize_prompt)."""
    import torch

    enc = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=max_length,
        add_special_tokens=True,
    )
    input_ids = enc["input_ids"]
    if input_ids.ndim == 1:
        input_ids = input_ids.unsqueeze(0)
    input_ids = input_ids.to(dtype=torch.long)

    bos_id = (
        tokenizer.bos_token_id
        if getattr(tokenizer, "bos_token_id", None) is not None
        else getattr(tokenizer, "eos_token_id", None)
    )
    if prepend_bos and bos_id is not None:
        if input_ids.shape[1] == 0 or int(input_ids[0, 0].item()) != int(bos_id):
            bos_tok = torch.tensor([[int(bos_id)]], dtype=input_ids.dtype)
            input_ids = torch.cat([bos_tok, input_ids], dim=1)[:, :max_length]
    if input_ids.shape[1] == 0:
        fallback_id = int(bos_id) if bos_id is not None else 0
        input_ids = torch.tensor([[fallback_id]], dtype=torch.long)
    return input_ids


def _run_forensic_4930_and_pythia70m_rederivation(
    docs_8: list[dict[str, Any]],
    device: Any,
) -> dict[str, Any]:
    """P8 / Audit v2 §2.6: read exact pilot 4930 checkpoint + all 5 PROMPT_CORPUS prompts and decompose."""
    import importlib.util
    import numpy as np
    import torch
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    from sdpa_dynamics.data import build_full_length_inputs
    from sdpa_dynamics.probe_hf import HFProbeHarness, ProbeIntervention, _repeat_kv, load_hf_model_fp32

    pilot_summary_path = REPO_ROOT / "results" / "open_weights" / "summary.json"
    exp2a_pilot_path = REPO_ROOT / "results" / "open_weights" / "exp2a_pythia_vs_marin.json"
    open_weights_script = REPO_ROOT / "experiments" / "run_open_weights.py"

    if not pilot_summary_path.exists():
        raise FileNotFoundError(f"P8: missing required pilot summary at {pilot_summary_path}")
    if not exp2a_pilot_path.exists():
        raise FileNotFoundError(f"P8: missing required pilot exp2a metadata at {exp2a_pilot_path}")
    if not open_weights_script.exists():
        raise FileNotFoundError(f"P8: missing required pilot script at {open_weights_script}")

    ps = json.loads(pilot_summary_path.read_text(encoding="utf-8"))
    rows = [r for r in ps.get("model_table", []) if "mean_beta_eff_std" in r]
    if not rows:
        raise ValueError(f"P8: no model_table rows with mean_beta_eff_std in {pilot_summary_path}")
    best_row = max(rows, key=lambda r: float(r["mean_beta_eff_std"]))
    pilot_ckpt = (str(best_row["model_id"]), str(best_row["revision"]))
    reported_val = float(best_row["mean_beta_eff_std"])

    exp2a_meta = json.loads(exp2a_pilot_path.read_text(encoding="utf-8"))
    pilot_cfg = exp2a_meta.get("metadata", {}).get("config")
    if not isinstance(pilot_cfg, dict):
        raise ValueError(f"P8: missing metadata.config in {exp2a_pilot_path}")
    max_length_small = int(pilot_cfg["max_length_small"])
    prepend_bos = bool(pilot_cfg["prepend_bos"])
    expected_prompt_ids = [str(pid) for pid in pilot_cfg.get("prompt_ids", [])]
    if not expected_prompt_ids:
        raise ValueError(f"P8: missing metadata.config.prompt_ids in {exp2a_pilot_path}")

    spec_mod = importlib.util.spec_from_file_location("legacy_open_weights", open_weights_script)
    if spec_mod is None or spec_mod.loader is None:
        raise RuntimeError(f"P8: could not load module spec from {open_weights_script}")
    mod = importlib.util.module_from_spec(spec_mod)
    spec_mod.loader.exec_module(mod)
    prompt_corpus = getattr(mod, "PROMPT_CORPUS", None)
    if not isinstance(prompt_corpus, list) or not prompt_corpus:
        raise ValueError(f"P8: PROMPT_CORPUS not found or empty in {open_weights_script}")

    prompt_by_id = {str(p["id"]): str(p["text"]) for p in prompt_corpus}
    missing_pids = [pid for pid in expected_prompt_ids if pid not in prompt_by_id]
    if missing_pids:
        raise ValueError(f"P8: prompt_ids missing from PROMPT_CORPUS: {missing_pids}")
    pilot_prompts = [(pid, prompt_by_id[pid]) for pid in expected_prompt_ids]

    # One-off inline replication of old pre-fix beta_eff_std logic across all 5 pilot prompts
    model, tok = load_hf_model_fp32(pilot_ckpt[0], revision=pilot_ckpt[1], attn_implementation="eager")
    model = model.to(device)
    n_layers_pilot = int(getattr(model.config, "num_hidden_layers", 0) or len(model.gpt_neox.layers))

    per_prompt_layers: list[list[dict[str, float]]] = []
    prompt_summaries: list[dict[str, Any]] = []
    prompt_layers_cur: list[dict[str, float]] = []

    def _diag_attn(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
        if scaling is None:
            scaling = float(getattr(module, "scaling", query.size(-1) ** -0.5))
        n_rep = query.shape[1] // key.shape[1]
        k_s = _repeat_kv(key, n_rep)
        v_s = _repeat_kv(value, n_rep)
        raw = torch.matmul(query.float(), k_s.float().transpose(-2, -1)) * float(scaling)
        T_cur = raw.shape[-1]
        if attention_mask is not None:
            cm = attention_mask[:, :, :, :T_cur].float()
            post_mask = raw + cm
        else:
            cm = torch.triu(torch.full((T_cur, T_cur), float("-inf"), device=raw.device), diagonal=1)
            post_mask = raw + cm

        # Replicate old metrics.py line 180 filter: isfinite & (> -1e4)
        old_valid = torch.isfinite(post_mask) & (post_mask > -1e4)
        tril = torch.tril(torch.ones((T_cur, T_cur), dtype=torch.bool, device=raw.device))
        masked_upper = ~tril
        leaked_masked = old_valid & masked_upper
        old_stds = []
        content_stds = []
        sink_col_max = float(raw[:, :, :, 0].abs().max().item())
        content_max = float(
            raw[:, :, 1:, 1:][tril[1:, 1:].unsqueeze(0).unsqueeze(0).expand(1, raw.shape[1], -1, -1)].abs().max().item()
        )
        min_masked_val = float(post_mask[0, 0][masked_upper].min().item()) if masked_upper.any() else 0.0
        max_masked_val = float(post_mask[0, 0][masked_upper].max().item()) if masked_upper.any() else 0.0
        for h in range(raw.shape[1]):
            v_old = post_mask[0, h][old_valid[0, h]]
            old_stds.append(float(v_old.std(unbiased=False).item()) if v_old.numel() > 1 else 0.0)
            v_c = raw[0, h, 1:, 1:][tril[1:, 1:]]
            content_stds.append(float(v_c.std(unbiased=False).item()) if v_c.numel() > 1 else 0.0)
        prompt_layers_cur.append(
            {
                "old_beta_eff_std_mean": float(np.mean(old_stds)),
                "old_beta_eff_std_max_head": float(np.max(old_stds)),
                "leaked_masked_entries": int(leaked_masked.sum().item()),
                "masked_min_val": min_masked_val,
                "masked_max_val": max_masked_val,
                "sink_col0_max_abs_raw": sink_col_max,
                "content_max_abs_raw": content_max,
                "content_only_std_mean": float(np.mean(content_stds)),
            }
        )
        attn_w = torch.softmax(post_mask, dim=-1, dtype=torch.float32)
        out = torch.matmul(attn_w.to(v_s.dtype), v_s).transpose(1, 2).contiguous()
        return out, attn_w.to(query.dtype)

    key_name = "forensic_4930_once"
    prev_impl = model.config._attn_implementation
    ALL_ATTENTION_FUNCTIONS[key_name] = _diag_attn
    model.config._attn_implementation = key_name
    try:
        with torch.no_grad():
            for pid, ptext in pilot_prompts:
                prompt_layers_cur = []
                input_ids = _tokenize_pilot_prompt(tok, ptext, max_length=max_length_small, prepend_bos=prepend_bos).to(device)
                model(input_ids=input_ids, use_cache=False)
                if len(prompt_layers_cur) != n_layers_pilot:
                    raise RuntimeError(
                        f"P8: expected {n_layers_pilot} layer traces for prompt '{pid}', got {len(prompt_layers_cur)}"
                    )
                per_prompt_layers.append(list(prompt_layers_cur))
                prompt_summaries.append(
                    {
                        "prompt_id": pid,
                        "seq_len": int(input_ids.shape[1]),
                        "mean_old_beta_eff_std": float(np.mean([r["old_beta_eff_std_mean"] for r in prompt_layers_cur])),
                        "total_leaked_masked_entries": int(sum(r["leaked_masked_entries"] for r in prompt_layers_cur)),
                    }
                )
    finally:
        model.config._attn_implementation = prev_impl
        ALL_ATTENTION_FUNCTIONS.pop(key_name, None)

    layer_breakdown: list[dict[str, float]] = []
    for l_idx in range(n_layers_pilot):
        rows_l = [pl[l_idx] for pl in per_prompt_layers]
        layer_breakdown.append(
            {
                "layer": int(l_idx),
                "old_beta_eff_std_mean": float(np.mean([r["old_beta_eff_std_mean"] for r in rows_l])),
                "old_beta_eff_std_max_head": float(np.max([r["old_beta_eff_std_max_head"] for r in rows_l])),
                "leaked_masked_entries_mean_per_prompt": float(np.mean([r["leaked_masked_entries"] for r in rows_l])),
                "leaked_masked_entries_total": int(sum(r["leaked_masked_entries"] for r in rows_l)),
                "masked_min_val": float(np.min([r["masked_min_val"] for r in rows_l])),
                "masked_max_val": float(np.max([r["masked_max_val"] for r in rows_l])),
                "sink_col0_max_abs_raw": float(np.max([r["sink_col0_max_abs_raw"] for r in rows_l])),
                "content_max_abs_raw": float(np.max([r["content_max_abs_raw"] for r in rows_l])),
                "content_only_std_mean": float(np.mean([r["content_only_std_mean"] for r in rows_l])),
            }
        )

    del model, tok
    gc.collect()

    # Re-derive Pythia-70M content-key logit spread/gap across pinned checkpoints on docs_8 (len 256)
    rederived: list[dict[str, Any]] = []
    for rev in ("step0", "step1000", "step10000", "step50000", "step143000"):
        m70, t70 = load_hf_model_fp32("EleutherAI/pythia-70m", revision=rev, attn_implementation="eager")
        h70 = HFProbeHarness(m70, device=device)
        p70 = build_full_length_inputs(docs_8[:4], t70, seq_len=256, first_token_condition="TEXT")
        o70 = h70.run_pass(
            p70, ProbeIntervention(mode="none"), batch_size=1,
            collect_attn_stats=True, compute_c_curve=False, compute_ov_ratios=True,
            capture_probe_residuals=False,
        )
        sp_vals = [float(l["logit_spread"].mean()) for l in o70["attn_stats"]]
        gp_vals = [float(l["logit_gap"].mean()) for l in o70["attn_stats"]]
        en_vals = [float(l["content_entropy"].mean()) for l in o70["attn_stats"]]
        sk_vals = [float(l["sink_mass"].mean()) for l in o70["attn_stats"]]
        rederived.append(
            {
                "revision": rev,
                "mean_logit_spread": float(np.mean(sp_vals)),
                "max_layer_logit_spread": float(np.max(sp_vals)),
                "mean_logit_gap": float(np.mean(gp_vals)),
                "mean_content_entropy": float(np.mean(en_vals)),
                "mean_sink_mass": float(np.mean(sk_vals)),
            }
        )
        del h70, m70, t70
        gc.collect()

    return {
        "pilot_reported_checkpoint": {"model_id": pilot_ckpt[0], "revision": pilot_ckpt[1]},
        "pilot_reported_mean_beta_eff_std": reported_val,
        "pilot_config_used": {
            "max_length_small": max_length_small,
            "prepend_bos": prepend_bos,
            "prompt_ids": expected_prompt_ids,
        },
        "recomputed_overall_mean_old_beta_eff_std": float(np.mean([l["old_beta_eff_std_mean"] for l in layer_breakdown])),
        "per_prompt_summaries": prompt_summaries,
        "forensic_layer_breakdown": layer_breakdown,
        "pythia_70m_rederived_content_spread_gap": rederived,
    }


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args._olmo2_worker is not None:
        return _run_olmo2_worker(
            Path(args._olmo2_worker[0]),
            Path(args._olmo2_worker[1]),
            device_str=args.device,
        )

    import numpy as np
    import torch

    from _v2_common import file_sha256, get_git_commit, utc_now_iso, write_json_atomic
    from sdpa_dynamics.data import (
        MODEL_SPECS,
        TIER_CONFIGS,
        build_full_length_inputs,
        build_left_truncation_inputs,
        build_or_load_pile_manifest,
        model_specs_as_dict,
        select_split_docs,
        validate_eval_context_length,
    )
    from sdpa_dynamics.metrics import compute_probe_clustering
    from sdpa_dynamics.probe_hf import (
        HFProbeHarness,
        ProbeIntervention,
        load_hf_model_fp32,
        resolve_device,
        verify_model_architecture,
    )
    from sdpa_dynamics.stats import document_bootstrap_ci, ols_slope_with_bootstrap

    dev = resolve_device(args.device)
    tier = TIER_CONFIGS[args.tier]
    out_filename = "gates.json" if args.tier == "pilot" else f"gates_{args.tier}.json"
    out_path = args.output_dir / out_filename
    if args.resume and out_path.exists():
        print(f"[Phase0] Found existing {out_path}; skipping (--resume).")
        return 0
    if out_path.exists() and not args.overwrite:
        raise FileExistsError(
            f"Refusing to overwrite existing Phase 0 output {out_path} without --overwrite (or --resume)."
        )

    print("[Phase0] Building/loading deterministic Pile-test manifest...")
    docs, manifest_meta = build_or_load_pile_manifest(args.manifest_dir)
    pilot_main_docs = select_split_docs(docs, split="natural_main", limit=tier.n_main)
    pilot_held_out_docs = select_split_docs(docs, split="natural_held_out", limit=tier.n_held_out)
    first8_docs = pilot_main_docs[: min(8, len(pilot_main_docs))]
    eval_len = tier.max_len  # 512 at pilot tier

    prereg_path = REPO_ROOT / "docs" / "PREREG_CHANGES.md"
    scope_path = REPO_ROOT / "docs" / "PROJECT_SCOPE.md"

    results: dict[str, Any] = {
        "phase": "Phase 0 Gates (G0, G1, Marin Audit, OLMo-2 Diagnostic, 4930 Forensic)",
        "metadata": {
            "tier": args.tier,
            "output_file": str(out_path),
            "prereg_changes_sha256": file_sha256(prereg_path) if prereg_path.exists() else None,
            "project_scope_sha256": file_sha256(scope_path) if scope_path.exists() else None,
            "g1_h1b_doc_overlap": {
                "g1_n_docs": len(pilot_main_docs),
                "g1_doc_ids": [d["doc_id"] for d in pilot_main_docs],
                "overlap_with_full_128_main": len(pilot_main_docs),
                "note": "G1 runs on the first 32 pilot natural_main docs; 128-doc full E2b overlaps on these 32 docs.",
            },
        },
        "tier": args.tier,
        "n_docs_g0_g1": len(pilot_main_docs),
        "n_docs_held_out": len(pilot_held_out_docs),
        "n_docs_olmo2": len(first8_docs),
        "eval_length": eval_len,
        "g1_c_grid": list(G1_C_GRID),
        "device": str(dev),
        "seed": int(args.seed),
        "timestamp": utc_now_iso(),
        "git_commit": get_git_commit(),
        "model_specs": model_specs_as_dict(),
        "manifest_meta": {
            "source_repo": manifest_meta["source_repo"],
            "source_file": manifest_meta["source_file"],
            "contamination_log": manifest_meta["contamination_log"],
            "n_natural_main": manifest_meta["n_natural_main"],
            "n_natural_held_out": manifest_meta["n_natural_held_out"],
            "n_code": manifest_meta["n_code"],
            "min_tokens": manifest_meta["min_tokens"],
        },
    }

    # 1. Forensic 4930 trace & Pythia-70M re-derivation
    if not args.skip_forensic_4930:
        print("[Phase0] Step 1: Running forensic 4930 trace & Pythia-70M re-derivation...")
        results["forensic_4930_and_pythia70m"] = _run_forensic_4930_and_pythia70m_rederivation(first8_docs, dev)

    # 2. Gate G0 on Pythia-160M and SmolLM2-135M (32 pilot docs, len 512, uncapped i >= 16, TEXT & BOS)
    g0_models = ("EleutherAI/pythia-160m", "HuggingFaceTB/SmolLM2-135M")
    g0_raw: dict[str, Any] = {}
    olmo2_ref_8docs: dict[str, dict[str, dict[str, Any]]] = {"TEXT": {}, "BOS": {}}

    for m_id in g0_models:
        validate_eval_context_length(m_id, eval_len)
        print(f"[Phase0] Step 2: Running Gate G0 on {m_id} (n={len(pilot_main_docs)}, len={eval_len})...")
        model, tok = load_hf_model_fp32(m_id, attn_implementation="eager")
        prep_text = build_full_length_inputs(pilot_main_docs, tok, seq_len=eval_len, first_token_condition="TEXT")
        prep_bos = build_full_length_inputs(pilot_main_docs, tok, seq_len=eval_len, first_token_condition="BOS")
        del model
        gc.collect()

        f1_f8 = _run_f1_to_f8_live_checks(m_id, prep_bos, prep_text, dev)

        model, tok = load_hf_model_fp32(m_id, attn_implementation="eager")
        arch_audit = verify_model_architecture(model, device=dev)
        harness = HFProbeHarness(model, device=dev)

        cond_evals: dict[str, Any] = {}
        for cond, prep in (("TEXT", prep_text), ("BOS", prep_bos)):
            out = harness.run_pass(
                prep,
                intervention=ProbeIntervention(mode="none"),
                batch_size=args.batch_size,
                collect_attn_stats=True,
                compute_c_curve=False,  # G0 uses ALL rows i >= 16 uncapped, no c-grid needed!
                compute_ov_ratios=True,
                capture_probe_residuals=False,
            )
            cond_evals[cond] = _evaluate_g0_on_pass(out, seed=args.seed)
            # Record exact first-8-doc TEXT (main) and BOS (secondary) values for matched OLMo-2 comparison
            n8 = len(first8_docs)
            s8 = float(np.mean([l["sink_mass"][:n8].mean() for l in out["attn_stats"]]))
            rv8 = float(np.median(np.concatenate([r[:n8].mean(axis=0) for r in out["ov_value_ratios"]])))
            olmo2_ref_8docs[cond][m_id] = {
                "n_docs": n8,
                "doc_ids": [d["doc_id"] for d in first8_docs],
                "mean_sink_mass": s8,
                "median_ov_value_ratio": rv8,
            }

        g0_raw[m_id] = {
            "arch_audit": arch_audit,
            "f1_to_f8": f1_f8,
            "conditions": cond_evals,
        }

        # Run Gate G1 immediately while Pythia-160M is loaded in RAM!
        # Uncentered rank(4) - rank(0.25) (primary TEXT, BOS cross-check) decides G1;
        # centered deltas and OLS slopes vs ln c are logged as diagnostics only.
        if m_id == "EleutherAI/pythia-160m":
            print(
                f"[Phase0] Step 5: Running Gate G1 on {m_id} "
                f"(n={len(pilot_main_docs)}, n_held_out={len(pilot_held_out_docs)}, "
                f"len={eval_len}, c={list(G1_C_GRID)}, TEXT & BOS)..."
            )
            g1_conds: dict[str, Any] = {}
            last_l = harness.n_layers - 1
            n_boot = 1000 if len(pilot_main_docs) >= 16 else 200
            ln_c_grid = np.log(np.asarray(G1_C_GRID, dtype=np.float64))
            for cond in ("TEXT", "BOS"):
                p_in = build_left_truncation_inputs(
                    pilot_main_docs, tok, [eval_len], first_token_condition=cond
                )[eval_len]
                h_in = build_left_truncation_inputs(
                    pilot_held_out_docs, tok, [eval_len], first_token_condition=cond
                )[eval_len]

                centered_by_c: dict[str, np.ndarray] = {}
                uncentered_by_c: dict[str, np.ndarray] = {}
                losses_by_c: dict[str, float] = {}
                for c_val in G1_C_GRID:
                    interv = ProbeIntervention(mode="I1", c=c_val, use_fast_path=True)
                    gmeans = harness.estimate_global_means(
                        h_in, intervention=interv, batch_size=args.batch_size, all_layers=False
                    )
                    g1_out = harness.run_pass(
                        p_in,
                        intervention=interv,
                        batch_size=args.batch_size,
                        collect_attn_stats=False,
                        compute_ov_ratios=False,
                        capture_probe_residuals=True,
                        capture_all_layer_residuals=False,
                    )
                    cl = compute_probe_clustering(
                        g1_out["probe_residuals"][last_l],
                        g1_out["pos0_residuals"][last_l],
                        global_mean=gmeans[last_l],
                        expected_rows=128,
                    )
                    key_c = str(c_val)
                    centered_by_c[key_c] = np.asarray(cl["erank_centered_per_doc"], dtype=np.float64)
                    uncentered_by_c[key_c] = np.asarray(cl["erank_uncentered_per_doc"], dtype=np.float64)
                    losses_by_c[key_c] = float(g1_out["probe_loss_mean"])

                centered_mat = np.stack([centered_by_c[str(c)] for c in G1_C_GRID], axis=1)
                uncentered_mat = np.stack([uncentered_by_c[str(c)] for c in G1_C_GRID], axis=1)

                centered_slope = ols_slope_with_bootstrap(
                    ln_c_grid, centered_mat, n_resamples=n_boot, seed=args.seed
                )
                uncentered_slope = ols_slope_with_bootstrap(
                    ln_c_grid, uncentered_mat, n_resamples=n_boot, seed=args.seed
                )
                centered_diff = document_bootstrap_ci(
                    centered_by_c["4.0"] - centered_by_c["0.25"], n_resamples=n_boot, seed=args.seed
                )
                uncentered_diff = document_bootstrap_ci(
                    uncentered_by_c["4.0"] - uncentered_by_c["0.25"], n_resamples=n_boot, seed=args.seed
                )

                g1_conds[cond] = {
                    "first_token_ids_sample": p_in.first_token_ids[:5],
                    "c_grid": list(G1_C_GRID),
                    "uncentered_delta_c4_minus_c025": uncentered_diff,
                    "erank_uncentered_by_c": {
                        str(c): document_bootstrap_ci(uncentered_by_c[str(c)], n_resamples=n_boot, seed=args.seed)
                        for c in G1_C_GRID
                    },
                    "loss_by_c": losses_by_c,
                    "diagnostics": {
                        "note": "Diagnostics only; uncentered_delta_c4_minus_c025 decides G1.",
                        "centered_delta_c4_minus_c025": centered_diff,
                        "centered_slope_vs_ln_c": centered_slope,
                        "uncentered_slope_vs_ln_c": uncentered_slope,
                        "erank_centered_by_c": {
                            str(c): document_bootstrap_ci(centered_by_c[str(c)], n_resamples=n_boot, seed=args.seed)
                            for c in G1_C_GRID
                        },
                    },
                }
            results["gate_G1_raw"] = g1_conds

        del harness, model, tok
        gc.collect()

    results["gate_G0_raw"] = g0_raw

    # 3. Marin Delphi audit + 32-doc G0 run (BOS main & TEXT secondary)
    marin_id = "marin-community/delphi-2e19-157Mparams-25.8Btokens"
    validate_eval_context_length(marin_id, eval_len)
    print(f"[Phase0] Step 3: Running Marin Delphi audit + G0 run on {marin_id}...")
    m_model, m_tok = load_hf_model_fp32(marin_id, attn_implementation="eager")
    marin_arch = verify_model_architecture(m_model, device=dev)
    m_harness = HFProbeHarness(m_model, device=dev)
    marin_conds: dict[str, Any] = {}
    for cond in ("BOS", "TEXT"):
        mp = build_full_length_inputs(pilot_main_docs, m_tok, seq_len=eval_len, first_token_condition=cond)
        mout = m_harness.run_pass(
            mp, intervention=ProbeIntervention(mode="none"), batch_size=args.batch_size,
            collect_attn_stats=True, compute_c_curve=False, compute_ov_ratios=True,
            capture_probe_residuals=False,
        )
        marin_conds[cond] = _evaluate_g0_on_pass(mout, seed=args.seed)

    # Also verify F3 exact 2x scaling on QK-Norm Marin (layer 0)
    mp_short = build_full_length_inputs(pilot_main_docs[:1], m_tok, seq_len=160, first_token_condition="BOS")
    m_c1 = m_harness.run_pass(mp_short, ProbeIntervention(mode="none"), collect_attn_stats=False, compute_ov_ratios=False, capture_probe_residuals=False, capture_layer0_debug=True)
    m_c2 = m_harness.run_pass(mp_short, ProbeIntervention(mode="I1", c=2.0), collect_attn_stats=False, compute_ov_ratios=False, capture_probe_residuals=False, capture_layer0_debug=True)
    z1 = m_c1["layer0_debug"]["raw_logits"]
    z2 = m_c2["layer0_debug"]["raw_logits"]
    marin_f3_rel = float((torch.max(torch.abs(z2 - 2.0 * z1)) / torch.max(torch.abs(2.0 * z1)).clamp(min=1e-8)).item())

    pythia_main_p95 = g0_raw["EleutherAI/pythia-160m"]["conditions"]["TEXT"]["all_layers"]["spread_p95"]
    pythia_main_med = g0_raw["EleutherAI/pythia-160m"]["conditions"]["TEXT"]["all_layers"]["spread_median"]
    marin_main_p95 = marin_conds["BOS"]["all_layers"]["spread_p95"]
    marin_main_med = marin_conds["BOS"]["all_layers"]["spread_median"]
    crit_a = bool(marin_arch["qk_norm_executed"])
    crit_b = bool(marin_arch["gain_sanity_pass"])
    crit_c = bool(marin_main_p95 < pythia_main_p95)
    rope_ok = bool(marin_arch["rope_audit"].get("inv_freq_matches_llama3_formula") is True)

    results["marin_audit"] = {
        "model_id": marin_id,
        "arch_audit": marin_arch,
        "F3_qk_norm_c2_rel_err": marin_f3_rel,
        "F3_qk_norm_pass": bool(marin_f3_rel < 1e-5),
        "g0_conditions": marin_conds,
        "role_classification": {
            "criterion_a_qk_norm_executes": crit_a,
            "criterion_b_gain_sanity_bound_pass": crit_b,
            "criterion_b_note": "Sanity bound (with d_h=128, unit gains give B=11.3); criterion (c) carries classification.",
            "criterion_c_marin_bos_p95_lt_pythia_text_p95": crit_c,
            "marin_bos_p95_24heads": marin_main_p95,
            "pythia_text_p95_144heads": pythia_main_p95,
            "secondary_marin_bos_median": marin_main_med,
            "secondary_pythia_text_median": pythia_main_med,
            "secondary_marin_text_p95": marin_conds["TEXT"]["all_layers"]["spread_p95"],
            "secondary_pythia_bos_p95": g0_raw["EleutherAI/pythia-160m"]["conditions"]["BOS"]["all_layers"]["spread_p95"],
            "rope_inv_freq_matches_llama3_formula": rope_ok,
            "assigned_role": "capped_temperature_contrast" if (crit_a and crit_b and crit_c) else "qk_norm_replication",
            "stop_trigger_contradicts_labels": bool((not crit_a) or (not rope_ok)),
        },
    }
    del m_harness, m_model, m_tok
    gc.collect()

    # 4. Matched first-8-doc OLMo-2 diagnostic in a subprocess (P7) with BOS inclusion bracket (Owner Call #1)
    if not args.skip_olmo2:
        olmo2_id = "allenai/OLMo-2-0425-1B"
        validate_eval_context_length(olmo2_id, eval_len)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        in_file = args.output_dir / "_olmo2_worker_in.json"
        out_file = args.output_dir / "_olmo2_worker_out.json"
        worker_payload = {
            "model_id": olmo2_id,
            "docs": first8_docs,
            "olmo2_ref_8docs": olmo2_ref_8docs,
            "eval_len": int(eval_len),
            "seed": int(args.seed),
        }
        try:
            in_file.write_text(json.dumps(worker_payload), encoding="utf-8")
            print(
                f"[Phase0] Step 4: Spawning OLMo-2 subprocess on first {len(first8_docs)} docs "
                "(parent holds zero loaded models)..."
            )
            subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--device",
                    args.device,
                    "--_olmo2-worker",
                    str(in_file),
                    str(out_file),
                ],
                check=True,
            )
            results["olmo2_diagnostic"] = json.loads(out_file.read_text(encoding="utf-8"))
        finally:
            in_file.unlink(missing_ok=True)
            out_file.unlink(missing_ok=True)

    _write_raw_then_evaluate_verdicts(out_path, results, g0_models)
    print(f"[Phase0] Complete. Verdicts: {json.dumps(results['verdicts'], indent=2)}")
    return 0


def _summarize_olmo2_diagnostic(
    *,
    olmo2_id: str,
    commit_sha: str,
    olmo2_main_cond: str,
    first8_docs: list[dict[str, Any]],
    olmo2_tok_lens: list[int],
    eval_len: int,
    olmo2_ref_8docs: dict[str, Any],
    olmo2_conds: dict[str, Any],
    finite_logits_ok: bool = True,
    pilot_summary_path: Path | None = REPO_ROOT / "results" / "open_weights" / "summary.json",
    pilot_rho_v_ref: float = 1.98,
) -> dict[str, Any]:
    """Build OLMo-2 diagnostic summary with BOS inclusion checks and measured rho_V vs pilot 1.98 diffs."""
    pilot_summary_rho_v: float | None = None
    if pilot_summary_path is not None and pilot_summary_path.exists():
        try:
            summary_data = json.loads(pilot_summary_path.read_text(encoding="utf-8"))
            for row in summary_data.get("model_table", []):
                if row.get("model_id") == olmo2_id or row.get("label") == "olmo2_1b_final":
                    if row.get("mean_rho_v_sink") is not None:
                        pilot_summary_rho_v = float(row["mean_rho_v_sink"])
                        break
            if pilot_summary_rho_v is None:
                tax = (
                    summary_data.get("headline_findings", {})
                    .get("exp2c_depth_and_sinks", {})
                    .get("general_sink_taxonomy", {})
                    .get("olmo2_1b_final", {})
                )
                if tax.get("mean_rho_v_sink") is not None:
                    pilot_summary_rho_v = float(tax["mean_rho_v_sink"])
        except Exception:
            pilot_summary_rho_v = None

    # Owner Call #1: Phase 0 inclusion check is BOS identically across OLMo-2, Pythia-160M, and SmolLM2-135M,
    # with TEXT logged alongside; OLMo-2's main_first_token (if ever included in E2-E4) is TEXT.
    ref_bos = olmo2_ref_8docs["BOS"]
    bos_sinks = [v["mean_sink_mass"] for v in ref_bos.values()]
    bos_rhovs = [v["median_ov_value_ratio"] for v in ref_bos.values()]
    o_sink_bos = float(olmo2_conds["BOS"]["mean_sink_mass"])
    o_rhov_bos = float(olmo2_conds["BOS"]["median_ov_value_ratio"])
    o_rhov_bos_mean = float(olmo2_conds["BOS"]["mean_ov_value_ratio"])
    in_sink_bos = bool(min(bos_sinks) <= o_sink_bos <= max(bos_sinks))
    in_rhov_bos = bool(min(bos_rhovs) <= o_rhov_bos <= max(bos_rhovs))

    ref_text = olmo2_ref_8docs["TEXT"]
    text_sinks = [v["mean_sink_mass"] for v in ref_text.values()]
    text_rhovs = [v["median_ov_value_ratio"] for v in ref_text.values()]
    o_rhov_text = float(olmo2_conds["TEXT"]["median_ov_value_ratio"])
    o_rhov_text_mean = float(olmo2_conds["TEXT"]["mean_ov_value_ratio"])
    in_sink_text = bool(min(text_sinks) <= float(olmo2_conds["TEXT"]["mean_sink_mass"]) <= max(text_sinks))
    in_rhov_text = bool(min(text_rhovs) <= o_rhov_text <= max(text_rhovs))

    ref_val = float(pilot_rho_v_ref)
    diff_bos_median = float(o_rhov_bos - ref_val)
    diff_bos_mean = float(o_rhov_bos_mean - ref_val)
    diff_text_median = float(o_rhov_text - ref_val)
    diff_text_mean = float(o_rhov_text_mean - ref_val)

    return {
        "model_id": olmo2_id,
        "commit_sha": commit_sha,
        "phase0_inclusion_condition": "BOS",
        "main_first_token": olmo2_main_cond,
        "subprocess_isolated": True,
        "finite_logits_verified": finite_logits_ok,
        "pilot_rho_v_reference": ref_val,
        "pilot_summary_rho_v_sink": pilot_summary_rho_v,
        "measured_rho_v_bos_median": o_rhov_bos,
        "measured_rho_v_bos_mean": o_rhov_bos_mean,
        "rho_v_bos_median_minus_pilot": diff_bos_median,
        "rho_v_bos_mean_minus_pilot": diff_bos_mean,
        "measured_rho_v_text_median": o_rhov_text,
        "measured_rho_v_text_mean": o_rhov_text_mean,
        "rho_v_text_median_minus_pilot": diff_text_median,
        "rho_v_text_mean_minus_pilot": diff_text_mean,
        "rho_v_vs_pilot_1_98": {
            "pilot_reference": ref_val,
            "pilot_summary_mean_rho_v_sink": pilot_summary_rho_v,
            "bos_median": o_rhov_bos,
            "bos_median_minus_pilot": diff_bos_median,
            "bos_mean": o_rhov_bos_mean,
            "bos_mean_minus_pilot": diff_bos_mean,
            "text_median": o_rhov_text,
            "text_median_minus_pilot": diff_text_median,
            "text_mean": o_rhov_text_mean,
            "text_mean_minus_pilot": diff_text_mean,
            "bos_median_minus_pilot_summary": (
                None if pilot_summary_rho_v is None else float(o_rhov_bos - pilot_summary_rho_v)
            ),
            "bos_mean_minus_pilot_summary": (
                None if pilot_summary_rho_v is None else float(o_rhov_bos_mean - pilot_summary_rho_v)
            ),
        },
        "n_docs": len(first8_docs),
        "doc_ids": [d["doc_id"] for d in first8_docs],
        "doc_token_lengths_olmo2": olmo2_tok_lens,
        "all_docs_ge_eval_len": bool(all(tl >= eval_len for tl in olmo2_tok_lens)),
        "descriptive_note": (
            "Descriptive point-value check on first 8 pilot main natural docs under BOS identically across "
            "OLMo-2, Pythia-160M, and SmolLM2-135M (no interval; comparing measured rho_V against pilot 1.98), "
            "with TEXT logged alongside. OLMo-2's main_first_token if included in E2-E4 is TEXT."
        ),
        "matched_reference_by_condition": olmo2_ref_8docs,
        "olmo2_conditions": olmo2_conds,
        "sink_in_pythia_smollm2_range": in_sink_bos,
        "ov_value_ratio_in_pythia_smollm2_range": in_rhov_bos,
        "secondary_text_sink_in_range": in_sink_text,
        "secondary_text_ov_value_ratio_in_range": in_rhov_text,
        "include_olmo2_in_e2_to_e4": bool(in_sink_bos and in_rhov_bos),
    }


def _run_olmo2_worker(in_json: Path, out_json: Path, device_str: str = "auto") -> int:
    """P7 isolated subprocess worker for matched first-8-doc OLMo-2 diagnostic."""
    import numpy as np
    import torch

    from _v2_common import write_json_atomic
    from sdpa_dynamics.data import (
        MODEL_SPECS,
        _encode_no_special,
        build_full_length_inputs,
        resolve_pinned_revision,
        validate_eval_context_length,
    )
    from sdpa_dynamics.probe_hf import (
        HFProbeHarness,
        ProbeIntervention,
        assert_model_float32,
        load_hf_model_fp32,
        resolve_device,
    )

    payload = json.loads(in_json.read_text(encoding="utf-8"))
    olmo2_id = str(payload["model_id"])
    first8_docs = payload["docs"]
    olmo2_ref_8docs = payload["olmo2_ref_8docs"]
    eval_len = int(payload["eval_len"])

    dev = resolve_device(device_str)
    validate_eval_context_length(olmo2_id, eval_len)
    commit_sha = resolve_pinned_revision(olmo2_id, "main")
    olmo2_main_cond = MODEL_SPECS[olmo2_id].main_first_token  # TEXT if included in E2-E4

    o_model, o_tok = load_hf_model_fp32(olmo2_id, revision="main", attn_implementation="eager")
    assert_model_float32(o_model)

    # Assert every one of the 8 docs has >= 512 tokens under OLMo-2's tokenizer
    olmo2_tok_lens = [len(_encode_no_special(o_tok, d["text"])) for d in first8_docs]
    if any(tl < eval_len for tl in olmo2_tok_lens):
        raise AssertionError(f"OLMo-2 token length < {eval_len}: {olmo2_tok_lens}")

    o_harness = HFProbeHarness(o_model, device=dev)
    olmo2_conds: dict[str, Any] = {}
    finite_logits_ok = True
    for cond in ("BOS", "TEXT"):
        op = build_full_length_inputs(first8_docs, o_tok, seq_len=eval_len, first_token_condition=cond)
        if cond == "BOS":
            with torch.no_grad():
                chk_logits = o_model(input_ids=op.input_ids[:1].to(dev), use_cache=False).logits
                if not torch.isfinite(chk_logits).all():
                    raise RuntimeError("OLMo-2 forward pass produced non-finite logits.")
                del chk_logits
        o_out = o_harness.run_pass(
            op,
            intervention=ProbeIntervention(mode="none"),
            batch_size=1,
            collect_attn_stats=True,
            compute_c_curve=False,
            compute_ov_ratios=True,
            capture_probe_residuals=False,
        )
        olmo2_conds[cond] = {
            "first_token_ids": op.first_token_ids,
            "mean_sink_mass": float(np.mean([l["sink_mass"].mean() for l in o_out["attn_stats"]])),
            "median_ov_value_ratio": float(
                np.median(np.concatenate([r.mean(axis=0) for r in o_out["ov_value_ratios"]]))
            ),
            "mean_ov_value_ratio": float(
                np.mean(np.concatenate([r.mean(axis=0) for r in o_out["ov_value_ratios"]]))
            ),
            "median_logit_spread": float(
                np.median(np.concatenate([l["logit_spread"].mean(axis=0) for l in o_out["attn_stats"]]))
            ),
        }

    del o_harness, o_model, o_tok
    gc.collect()

    diag_result = _summarize_olmo2_diagnostic(
        olmo2_id=olmo2_id,
        commit_sha=commit_sha,
        olmo2_main_cond=olmo2_main_cond,
        first8_docs=first8_docs,
        olmo2_tok_lens=olmo2_tok_lens,
        eval_len=eval_len,
        olmo2_ref_8docs=olmo2_ref_8docs,
        olmo2_conds=olmo2_conds,
        finite_logits_ok=finite_logits_ok,
    )
    write_json_atomic(out_json, diag_result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
