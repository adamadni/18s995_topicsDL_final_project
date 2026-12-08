"""Experiment E4 CLI: First-token sink ablations crossed with temperature (tests H3 & D4).

Runs:
- B1 (mask & renormalize) and B2 (zero without renormalizing) crossed with c in {0.5, 1, 2, 4}
  on Pythia-160M, SmolLM2-135M, Marin Delphi-157M, and GPT-2 under both TEXT and BOS.
- B3 (causal mean-value sink), B4 (attraction sink), and B5 (head-class & layer-third scopes)
  at c = 1 on Pythia-160M and SmolLM2-135M.
- Evaluates H3 (B1 rank loss per unit removed mass vs ln c, and B1 - B2 gap > 0 at every c)
  and D4 (excess concentration index (observed - null) / null vs offline mechanical null).
"""

from __future__ import annotations

import argparse
import gc
import math
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT / "experiments") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "experiments"))

DEFAULT_E4_MODELS: tuple[str, ...] = (
    "EleutherAI/pythia-160m",
    "HuggingFaceTB/SmolLM2-135M",
    "marin-community/delphi-2e19-157Mparams-25.8Btokens",
    "openai-community/gpt2",
)
B3_B5_MODELS: tuple[str, ...] = (
    "EleutherAI/pythia-160m",
    "HuggingFaceTB/SmolLM2-135M",
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Aligned v6 E4 (tests H3 & D4).")
    parser.add_argument("--tier", choices=("smoke", "pilot", "full"), default="full")
    parser.add_argument("--models", nargs="+", default=list(DEFAULT_E4_MODELS))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--manifest-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/e4"))
    parser.add_argument("--gates-path", type=Path, default=Path("results/phase0/gates.json"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rules-config", type=Path, default=None, help="Optional JSON overriding head_display/H2/H3/D1/D4 thresholds.")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--offline-smoke", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    import numpy as np
    import pandas as pd
    import torch

    from _v2_common import (
        assert_phase0_gates_passed,
        build_offline_smoke_model_and_tokenizer,
        get_git_commit,
        make_offline_smoke_docs,
        utc_now_iso,
        write_json_atomic,
        write_table_parquet_and_csv,
    )
    from sdpa_dynamics.data import (
        MODEL_SPECS,
        TIER_CONFIGS,
        build_left_truncation_inputs,
        build_or_load_pile_manifest,
        canonicalize_model_id,
        resolve_pinned_revision,
        select_split_docs,
        validate_eval_context_length,
    )
    from sdpa_dynamics.metrics import compute_probe_clustering
    from sdpa_dynamics.probe_hf import (
        HFProbeHarness,
        ProbeIntervention,
        get_layer_third_indices,
        load_hf_model_fp32,
        resolve_device,
    )
    from sdpa_dynamics.stats import document_bootstrap_ci, load_decision_rules, ols_slope_with_bootstrap

    gate_data = assert_phase0_gates_passed(
        args.tier, args.gates_path, offline_smoke=args.offline_smoke
    )

    tier = TIER_CONFIGS[args.tier]
    dev = resolve_device(args.device)
    rules = load_decision_rules(args.rules_config)
    c_grid = [0.5, 1.0, 2.0, 4.0] if args.tier != "smoke" else [0.5, 1.0, 4.0]

    if args.offline_smoke:
        docs = make_offline_smoke_docs(n_main=tier.n_main, n_held_out=tier.n_held_out, n_code=tier.n_code)
    else:
        docs, _ = build_or_load_pile_manifest(args.manifest_dir)

    main_docs = select_split_docs(docs, split="natural_main", limit=tier.n_main)
    held_out_docs = select_split_docs(docs, split="natural_held_out", limit=tier.n_held_out)
    n_boot = 1000 if tier.n_main >= 16 else 200
    summary_models: list[dict[str, Any]] = []

    for raw_model_id in args.models:
        model_id = canonicalize_model_id(raw_model_id)
        spec = MODEL_SPECS.get(model_id)
        short = spec.short_name if spec else model_id.replace("/", "_")
        out_path = args.output_dir / f"e4_{short}.json"
        if args.resume and out_path.exists():
            print(f"[E4] Resuming from existing {out_path}")
            continue

        eval_len = min(tier.max_len, spec.eval_max_length if spec else tier.max_len)
        validate_eval_context_length(model_id, eval_len)
        main_cond = spec.main_first_token if spec else "TEXT"

        if args.offline_smoke:
            commit_sha = "offline-smoke"
            model, tok = build_offline_smoke_model_and_tokenizer(model_id, seed=args.seed)
        else:
            commit_sha = resolve_pinned_revision(model_id, "main")
            model, tok = load_hf_model_fp32(model_id, revision="main", attn_implementation="eager")

        harness = HFProbeHarness(model, device=dev)
        last_l = harness.n_layers - 1
        table_rows: list[dict[str, Any]] = []
        cond_out: dict[str, Any] = {}

        for cond in ("TEXT", "BOS"):
            m_in = build_left_truncation_inputs(main_docs, tok, [eval_len], first_token_condition=cond)[eval_len]
            h_in = build_left_truncation_inputs(held_out_docs, tok, [eval_len], first_token_condition=cond)[eval_len]

            # Unablated baselines at every c (plus fixed secondary-sink columns & mechanical null)
            baselines: dict[float, dict[str, Any]] = {}
            b1_vs_c: dict[float, dict[str, Any]] = {}
            b2_vs_c: dict[float, dict[str, Any]] = {}
            b1_norm_loss_cols: list[np.ndarray] = []
            b1_minus_b2_all_pos = True

            for c_val in c_grid:
                base_interv = ProbeIntervention(mode="I1", c=c_val, use_fast_path=False)
                gm_base = harness.estimate_global_means(h_in, intervention=base_interv, batch_size=args.batch_size, all_layers=False)
                base_pass = harness.run_pass(
                    m_in, intervention=base_interv, batch_size=args.batch_size,
                    collect_attn_stats=True, compute_c_curve=False, compute_ov_ratios=(abs(c_val - 1.0) < 1e-6),
                    compute_mechanical_null=True, capture_probe_residuals=True, capture_all_layer_residuals=False,
                )
                base_cl = compute_probe_clustering(
                    base_pass["probe_residuals"][last_l], base_pass["pos0_residuals"][last_l],
                    global_mean=gm_base[last_l], expected_rows=m_in.probe_len,
                )
                fixed_sec_cols = [l["top5_cols"] for l in base_pass["attn_stats"]]
                # Per-doc removed sink mass (mean across layers & heads)
                removed_mass_per_doc = np.mean(
                    [l["sink_mass"].mean(axis=1) for l in base_pass["attn_stats"]], axis=0
                )  # (N,)
                null_conc_per_doc = np.mean(
                    [l["concentration_index"].mean(axis=1) for l in base_pass["mechanical_null"]], axis=0
                )  # (N,)
                null_sec_per_doc = np.mean(
                    [l["secondary_sink_mass"].mean(axis=1) for l in base_pass["mechanical_null"]], axis=0
                )
                base_erank = np.asarray(base_cl["erank_centered_per_doc"], dtype=np.float64)
                base_loss = np.asarray(base_pass["probe_loss_per_doc"], dtype=np.float64)
                baselines[c_val] = {
                    "base_erank": base_erank,
                    "base_loss": base_loss,
                    "removed_mass": removed_mass_per_doc,
                    "null_conc": null_conc_per_doc,
                    "null_sec": null_sec_per_doc,
                    "fixed_sec_cols": fixed_sec_cols,
                    "attn_stats": base_pass["attn_stats"],
                    "ov_ratios": base_pass["ov_value_ratios"],
                }

                # Run B1 and B2 at this c
                for ab_mode, target_dict in (("B1", b1_vs_c), ("B2", b2_vs_c)):
                    ab_interv = ProbeIntervention(mode=ab_mode, c=c_val, use_fast_path=False)
                    gm_ab = harness.estimate_global_means(h_in, intervention=ab_interv, batch_size=args.batch_size, all_layers=False)
                    ab_pass = harness.run_pass(
                        m_in, intervention=ab_interv, batch_size=args.batch_size,
                        collect_attn_stats=True, compute_c_curve=False, compute_ov_ratios=False,
                        fixed_secondary_cols_per_layer=fixed_sec_cols,
                        capture_probe_residuals=True, capture_all_layer_residuals=False,
                    )
                    ab_cl = compute_probe_clustering(
                        ab_pass["probe_residuals"][last_l], ab_pass["pos0_residuals"][last_l],
                        global_mean=gm_ab[last_l], expected_rows=m_in.probe_len,
                    )
                    ab_erank = np.asarray(ab_cl["erank_centered_per_doc"], dtype=np.float64)
                    rank_loss = base_erank - ab_erank  # positive = rank dropped (more clustering)
                    rank_loss_per_mass = rank_loss / np.maximum(removed_mass_per_doc, 1e-6)
                    loss_delta = np.asarray(ab_pass["probe_loss_per_doc"], dtype=np.float64) - base_loss

                    obs_conc_per_doc = np.mean(
                        [l["concentration_index"].mean(axis=1) for l in ab_pass["attn_stats"]], axis=0
                    )
                    obs_sec_per_doc = np.mean(
                        [l["secondary_sink_mass"].mean(axis=1) for l in ab_pass["attn_stats"]], axis=0
                    )
                    excess_conc_per_doc = (obs_conc_per_doc - null_conc_per_doc) / np.maximum(null_conc_per_doc, 1e-12)
                    excess_sec_per_doc = obs_sec_per_doc - null_sec_per_doc

                    entry = {
                        "c": c_val,
                        "ablation": ab_mode,
                        "removed_sink_mass": document_bootstrap_ci(removed_mass_per_doc, n_resamples=n_boot, seed=args.seed),
                        "rank_loss_raw": document_bootstrap_ci(rank_loss, n_resamples=n_boot, seed=args.seed),
                        "rank_loss_per_unit_mass": document_bootstrap_ci(rank_loss_per_mass, n_resamples=n_boot, seed=args.seed),
                        "loss_delta": document_bootstrap_ci(loss_delta, n_resamples=n_boot, seed=args.seed),
                        "concentration_observed": document_bootstrap_ci(obs_conc_per_doc, n_resamples=n_boot, seed=args.seed),
                        "concentration_mechanical_null": document_bootstrap_ci(null_conc_per_doc, n_resamples=n_boot, seed=args.seed),
                        "concentration_excess_rel": document_bootstrap_ci(excess_conc_per_doc, n_resamples=n_boot, seed=args.seed),
                        "secondary_sink_excess": document_bootstrap_ci(excess_sec_per_doc, n_resamples=n_boot, seed=args.seed),
                        "_rank_loss_per_doc": rank_loss,
                        "_rank_loss_per_mass_per_doc": rank_loss_per_mass,
                    }
                    target_dict[c_val] = entry
                    table_rows.append(
                        {
                            "model_id": model_id, "condition": cond, "ablation": ab_mode, "c": c_val,
                            "removed_sink_mass": entry["removed_sink_mass"]["estimate"],
                            "rank_loss_raw": entry["rank_loss_raw"]["estimate"],
                            "rank_loss_per_unit_mass": entry["rank_loss_per_unit_mass"]["estimate"],
                            "loss_delta": entry["loss_delta"]["estimate"],
                            "conc_excess_rel": entry["concentration_excess_rel"]["estimate"],
                        }
                    )

                b1_norm_loss_cols.append(b1_vs_c[c_val]["_rank_loss_per_mass_per_doc"])
                b1_minus_b2 = b1_vs_c[c_val]["_rank_loss_per_doc"] - b2_vs_c[c_val]["_rank_loss_per_doc"]
                gap_boot = document_bootstrap_ci(b1_minus_b2, n_resamples=n_boot, seed=args.seed)
                b1_vs_c[c_val]["b1_minus_b2_rank_loss"] = gap_boot
                if not (
                    gap_boot["defined"]
                    and gap_boot["ci_low"] is not None
                    and gap_boot["ci_low"] > float(rules.h3.b1_minus_b2_ci_low_min)
                ):
                    b1_minus_b2_all_pos = False

            # H3 slope of B1 rank loss per unit removed mass against ln(c)
            h3_slope = ols_slope_with_bootstrap(
                np.log(np.asarray(c_grid, dtype=np.float64)),
                np.column_stack(b1_norm_loss_cols),
                n_resamples=n_boot,
                seed=args.seed,
            )
            h3_slope_pos = bool(
                h3_slope["defined"]
                and h3_slope["ci_low"] is not None
                and h3_slope["ci_low"] > float(rules.h3.slope_ci_low_min)
            )

            # D4 at c=1
            d4_ci = b1_vs_c[1.0]["concentration_excess_rel"]
            d4_supported = bool(
                d4_ci["defined"]
                and d4_ci["ci_low"] is not None
                and d4_ci["ci_low"] > float(rules.d4.excess_supported_ci_low_min)
            )
            d4_falsified = bool(
                d4_ci["defined"]
                and d4_ci["ci_high"] is not None
                and d4_ci["ci_high"] < float(rules.d4.excess_falsified_ci_high_max)
            )
            weak_sink_c1 = bool(
                b1_vs_c[1.0]["removed_sink_mass"]["defined"]
                and b1_vs_c[1.0]["removed_sink_mass"]["estimate"] is not None
                and float(b1_vs_c[1.0]["removed_sink_mass"]["estimate"]) < float(rules.h3.weak_sink_threshold)
            )

            # B3, B4, B5 at c=1 on Pythia-160M and SmolLM2 (main condition)
            b3_b5: dict[str, Any] = {}
            if model_id in B3_B5_MODELS and cond == main_cond:
                base1 = baselines[1.0]
                for ab_mode in ("B3", "B4"):
                    interv = ProbeIntervention(mode=ab_mode, c=1.0, use_fast_path=False)
                    gm_ab = harness.estimate_global_means(h_in, intervention=interv, batch_size=args.batch_size, all_layers=False)
                    ab_pass = harness.run_pass(
                        m_in, intervention=interv, batch_size=args.batch_size,
                        collect_attn_stats=False, compute_ov_ratios=False,
                        capture_probe_residuals=True, capture_all_layer_residuals=False,
                    )
                    ab_cl = compute_probe_clustering(
                        ab_pass["probe_residuals"][last_l], ab_pass["pos0_residuals"][last_l],
                        global_mean=gm_ab[last_l], expected_rows=m_in.probe_len,
                    )
                    ab_erank = np.asarray(ab_cl["erank_centered_per_doc"], dtype=np.float64)
                    b3_b5[ab_mode] = {
                        "rank_loss_raw": document_bootstrap_ci(base1["base_erank"] - ab_erank, n_resamples=n_boot, seed=args.seed),
                        "cosine_to_first_token": document_bootstrap_ci(ab_cl["cosine_to_first_token_per_doc"], n_resamples=n_boot, seed=args.seed),
                        "loss_delta": document_bootstrap_ci(np.asarray(ab_pass["probe_loss_per_doc"]) - base1["base_loss"], n_resamples=n_boot, seed=args.seed),
                    }

                # B5: sink heads only vs non-sink heads only, and early/middle/late layer thirds
                sink_head_masks = {}
                non_sink_head_masks = {}
                for l_i in range(harness.n_layers):
                    s_mean = base1["attn_stats"][l_i]["sink_mass"].mean(axis=0)
                    mask = torch.as_tensor(s_mean > float(rules.head_display.sink_mass_threshold), dtype=torch.bool)
                    sink_head_masks[l_i] = mask
                    non_sink_head_masks[l_i] = ~mask

                for scope_name, lset, hmask in (
                    ("sink_heads", None, sink_head_masks),
                    ("non_sink_heads", None, non_sink_head_masks),
                    ("early_layers", get_layer_third_indices(harness.n_layers, "early"), None),
                    ("middle_layers", get_layer_third_indices(harness.n_layers, "middle"), None),
                    ("late_layers", get_layer_third_indices(harness.n_layers, "late"), None),
                ):
                    for ab_mode in ("B1", "B2"):
                        interv = ProbeIntervention(
                            mode="B5",
                            b5_base_ablation=ab_mode,
                            c=1.0,
                            layer_subset=lset,
                            head_mask_per_layer=hmask,
                            use_fast_path=False,
                        )
                        gm_ab = harness.estimate_global_means(h_in, intervention=interv, batch_size=args.batch_size, all_layers=False)
                        ab_pass = harness.run_pass(
                            m_in, intervention=interv, batch_size=args.batch_size,
                            collect_attn_stats=False, compute_ov_ratios=False,
                            capture_probe_residuals=True, capture_all_layer_residuals=False,
                        )
                        ab_cl = compute_probe_clustering(
                            ab_pass["probe_residuals"][last_l], ab_pass["pos0_residuals"][last_l],
                            global_mean=gm_ab[last_l], expected_rows=m_in.probe_len,
                        )
                        ab_erank = np.asarray(ab_cl["erank_centered_per_doc"], dtype=np.float64)
                        b3_b5[f"B5_{scope_name}_{ab_mode}"] = {
                            "rank_loss_raw": document_bootstrap_ci(base1["base_erank"] - ab_erank, n_resamples=n_boot, seed=args.seed),
                            "loss_delta": document_bootstrap_ci(np.asarray(ab_pass["probe_loss_per_doc"]) - base1["base_loss"], n_resamples=n_boot, seed=args.seed),
                        }

            # Strip private arrays
            for d in (b1_vs_c, b2_vs_c):
                for v in d.values():
                    v.pop("_rank_loss_per_doc", None)
                    v.pop("_rank_loss_per_mass_per_doc", None)

            cond_out[cond] = {
                "B1_by_c": {str(k): v for k, v in b1_vs_c.items()},
                "B2_by_c": {str(k): v for k, v in b2_vs_c.items()},
                "B3_B5": b3_b5,
                "weak_sink_at_c1": weak_sink_c1,
                "h3_decision": {
                    "b1_per_unit_mass_slope_vs_ln_c": h3_slope,
                    "slope_positive_excludes_zero": h3_slope_pos,
                    "b1_minus_b2_above_zero_all_c": bool(b1_minus_b2_all_pos),
                    "supported": bool(h3_slope_pos and b1_minus_b2_all_pos),
                    "falsified": bool((not h3_slope_pos) or (not b1_minus_b2_all_pos)),
                },
                "d4_decision": {
                    "excess_concentration_at_c1": d4_ci,
                    "supported": d4_supported,
                    "falsified": d4_falsified,
                    "inconclusive": bool(not d4_supported and not d4_falsified),
                },
            }

        tables = write_table_parquet_and_csv(pd.DataFrame(table_rows), args.output_dir / f"e4_{short}_table")
        payload = {
            "experiment": "E4",
            "model_id": model_id,
            "revision": "main",
            "commit_sha": commit_sha,
            "tier": args.tier,
            "phase0_gates_checked": gate_data is not None,
            "n_docs": tier.n_main,
            "n_held_out": tier.n_held_out,
            "eval_length": eval_len,
            "main_first_token": main_cond,
            "c_grid": c_grid,
            "timestamp": utc_now_iso(),
            "git_commit": get_git_commit(),
            "decision_rules_config": rules.to_dict(),
            "conditions": cond_out,
            "tables": tables,
        }
        write_json_atomic(out_path, payload)
        summary_models.append(
            {
                "model_id": model_id,
                "h3": cond_out[main_cond]["h3_decision"],
                "d4": cond_out[main_cond]["d4_decision"],
            }
        )
        del harness, model, tok
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    write_json_atomic(
        args.output_dir / "summary.json",
        {
            "experiment": "E4",
            "tier": args.tier,
            "n_docs": tier.n_main,
            "timestamp": utc_now_iso(),
            "git_commit": get_git_commit(),
            "models": summary_models,
        },
    )
    print(f"[E4] Done ({len(summary_models)} models, tier={args.tier}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
