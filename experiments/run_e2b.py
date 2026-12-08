"""Experiment E2b CLI: Causal temperature interventions and clustering (tests H1b & H1c).

Supports:
- ``--domain natural|code`` (Audit v2 §2.3)
- ``--route-only`` (Audit v2 §2.4 & Audit v3 §5: G1-failure branch running I3 and I4 at
  context 2048 [tier-capped], 9-value c sweep, main first-token condition, on Pythia-160M
  and SmolLM2-135M).
- Interventions I1–I6 with held-out 32-doc global mean recomputed per (intervention, c),
  reachability-checked I6 MLP/relative-RMS-noise calibration, pre-registered H1b/I6 overlap
  rule, H1c <= 0 falsifier, and exploratory E2a shift check.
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

DEFAULT_E2B_I1_MODELS: tuple[str, ...] = (
    "EleutherAI/pythia-160m",
    "EleutherAI/pythia-70m",
    "EleutherAI/pythia-410m",
    "HuggingFaceTB/SmolLM2-135M",
    "marin-community/delphi-2e19-157Mparams-25.8Btokens",
    "openai-community/gpt2",
)
MAIN_ROUTE_MODELS: tuple[str, ...] = (
    "EleutherAI/pythia-160m",
    "HuggingFaceTB/SmolLM2-135M",
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Aligned v6 E2b (tests H1b & H1c).")
    parser.add_argument("--tier", choices=("smoke", "pilot", "full"), default="full")
    parser.add_argument("--models", nargs="+", default=list(DEFAULT_E2B_I1_MODELS))
    parser.add_argument("--domain", choices=("natural", "code"), default="natural")
    parser.add_argument(
        "--route-only",
        action="store_true",
        help="G1-failure branch: run only I3/I4 route decomposition on Pythia-160M & SmolLM2.",
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--manifest-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/e2b"))
    parser.add_argument("--gates-path", type=Path, default=Path("results/phase0/gates.json"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rules-config", type=Path, default=None, help="Optional JSON overriding head_display/H2/H3/D1/D4 thresholds.")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--offline-smoke", action="store_true")
    return parser.parse_args(argv)


def _eval_condition_point(
    harness: Any,
    main_inputs: Any,
    held_out_inputs: Any,
    intervention: Any,
    batch_size: int,
    seed: int,
    collect_attn_stats: bool = True,
) -> dict[str, Any]:
    """Run one (intervention, c) point, recomputing held-out global mean & 128-row clustering."""
    import numpy as np

    from sdpa_dynamics.metrics import compute_probe_clustering
    from sdpa_dynamics.stats import document_bootstrap_ci

    global_means = harness.estimate_global_means(
        held_out_inputs,
        intervention=intervention,
        batch_size=batch_size,
        all_layers=False,
    )
    out = harness.run_pass(
        main_inputs,
        intervention=intervention,
        batch_size=batch_size,
        collect_attn_stats=collect_attn_stats,
        compute_c_curve=False,
        compute_ov_ratios=False,
        capture_probe_residuals=True,
        capture_all_layer_residuals=False,
    )
    last_l = harness.n_layers - 1
    clust = compute_probe_clustering(
        out["probe_residuals"][last_l],
        out["pos0_residuals"][last_l],
        global_mean=global_means[last_l],
        expected_rows=main_inputs.probe_len,
    )
    n_boot = 1000 if main_inputs.input_ids.shape[0] >= 16 else 200
    res: dict[str, Any] = {
        "c": float(intervention.c),
        "mode": intervention.mode,
        "loss": document_bootstrap_ci(out["probe_loss_per_doc"], n_resamples=n_boot, seed=seed),
        "erank_centered": document_bootstrap_ci(clust["erank_centered_per_doc"], n_resamples=n_boot, seed=seed),
        "erank_uncentered": document_bootstrap_ci(clust["erank_uncentered_per_doc"], n_resamples=n_boot, seed=seed),
        "centered_cosine": document_bootstrap_ci(clust["centered_cosine_per_doc"], n_resamples=n_boot, seed=seed),
        "raw_cosine": document_bootstrap_ci(clust["raw_cosine_per_doc"], n_resamples=n_boot, seed=seed),
        "cosine_to_first_token": document_bootstrap_ci(clust["cosine_to_first_token_per_doc"], n_resamples=n_boot, seed=seed),
        "first_token_norm_ratio": document_bootstrap_ci(clust["first_token_norm_ratio_per_doc"], n_resamples=n_boot, seed=seed),
        "erank_centered_per_doc": clust["erank_centered_per_doc"],
        "erank_uncentered_per_doc": clust["erank_uncentered_per_doc"],
        "loss_per_doc": out["probe_loss_per_doc"].tolist(),
    }
    if collect_attn_stats and out["attn_stats"]:
        st_all = out["attn_stats"]
        res["realized_content_entropy_mean"] = float(np.mean([l["content_entropy"].mean() for l in st_all]))
        res["realized_sink_mass_mean"] = float(np.mean([l["sink_mass"].mean() for l in st_all]))
        res["realized_logit_spread_mean"] = float(np.mean([l["logit_spread"].mean() for l in st_all]))
    return res


def _fit_sweep_slope(points: list[dict[str, Any]], key: str, seed: int) -> dict[str, Any]:
    import numpy as np

    from sdpa_dynamics.stats import ols_slope_with_bootstrap

    ln_c = np.array([math.log(p["c"]) for p in points], dtype=np.float64)
    y_mat = np.column_stack([np.asarray(p[f"{key}_per_doc"], dtype=np.float64) for p in points])
    n_boot = 1000 if y_mat.shape[0] >= 16 else 200
    return ols_slope_with_bootstrap(ln_c, y_mat, n_resamples=n_boot, seed=seed)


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
    from sdpa_dynamics.probe_hf import (
        HFProbeHarness,
        ProbeIntervention,
        calibrate_i6_control,
        get_layer_third_indices,
        load_hf_model_fp32,
        resolve_device,
    )
    from sdpa_dynamics.stats import check_h1b_i6_same_change, document_bootstrap_ci, load_decision_rules

    gate_data = assert_phase0_gates_passed(
        args.tier,
        args.gates_path,
        experiment="E2b",
        route_only=args.route_only,
    )

    tier = TIER_CONFIGS[args.tier]
    dev = resolve_device(args.device)
    rules = load_decision_rules(args.rules_config)
    c_grid = np.geomspace(0.25, 4.0, 3 if args.tier == "smoke" else 9).tolist()

    if args.offline_smoke:
        docs = make_offline_smoke_docs(n_main=tier.n_main, n_held_out=tier.n_held_out, n_code=tier.n_code)
    else:
        docs, _ = build_or_load_pile_manifest(args.manifest_dir)

    split_name = "natural_main" if args.domain == "natural" else "code"
    n_docs = tier.n_main if args.domain == "natural" else tier.n_code
    main_docs = select_split_docs(docs, split=split_name, limit=n_docs)
    held_out_docs = select_split_docs(docs, split="natural_held_out", limit=tier.n_held_out)

    models_to_run = list(MAIN_ROUTE_MODELS) if args.route_only else list(args.models)
    summary_models: list[dict[str, Any]] = []

    for raw_model_id in models_to_run:
        model_id = canonicalize_model_id(raw_model_id)
        spec = MODEL_SPECS.get(model_id)
        short = spec.short_name if spec else model_id.replace("/", "_")
        suffix = f"{short}_{args.domain}{'_route_only' if args.route_only else ''}"
        out_path = args.output_dir / f"e2b_{suffix}.json"
        if args.resume and out_path.exists():
            print(f"[E2b] Resuming from existing {out_path}")
            continue

        eval_len = min(tier.max_len, spec.eval_max_length if spec else tier.max_len)
        ctx_lengths = [256, eval_len] if (eval_len > 256 and not args.route_only) else [eval_len]
        for L_ctx in ctx_lengths:
            validate_eval_context_length(model_id, L_ctx)
        main_cond = spec.main_first_token if spec else "TEXT"

        if args.offline_smoke:
            commit_sha = "offline-smoke"
            model, tok = build_offline_smoke_model_and_tokenizer(model_id, seed=args.seed)
        else:
            commit_sha = resolve_pinned_revision(model_id, "main")
            model, tok = load_hf_model_fp32(model_id, revision="main", attn_implementation="eager")

        harness = HFProbeHarness(model, device=dev)
        table_rows: list[dict[str, Any]] = []
        i1_results: dict[str, Any] = {}
        route_results: dict[str, Any] = {}
        i2_results: dict[str, Any] = {}
        i5_results: dict[str, Any] = {}
        i6_results: dict[str, Any] = {}

        # I1 sweep across contexts and both first-token conditions (skipped if --route-only)
        if not args.route_only:
            for cond in ("TEXT", "BOS"):
                trunc_main = build_left_truncation_inputs(
                    main_docs, tok, ctx_lengths, first_token_condition=cond, anchor_end=eval_len, domain=args.domain
                )
                trunc_ho = build_left_truncation_inputs(
                    held_out_docs, tok, ctx_lengths, first_token_condition=cond, anchor_end=eval_len, domain="natural"
                )
                for ctx_l in ctx_lengths:
                    pts = []
                    for c_val in c_grid:
                        pt = _eval_condition_point(
                            harness,
                            trunc_main[ctx_l],
                            trunc_ho[ctx_l],
                            ProbeIntervention(mode="I1", c=float(c_val), use_fast_path=False),
                            batch_size=args.batch_size,
                            seed=args.seed,
                            collect_attn_stats=True,
                        )
                        pts.append(pt)
                        table_rows.append(
                            {
                                "model_id": model_id, "intervention": "I1", "condition": cond,
                                "context_len": ctx_l, "c": c_val,
                                "erank_centered": pt["erank_centered"]["estimate"],
                                "erank_uncentered": pt["erank_uncentered"]["estimate"],
                                "loss": pt["loss"]["estimate"],
                            }
                        )
                    slope_c = _fit_sweep_slope(pts, "erank_centered", args.seed)
                    slope_u = _fit_sweep_slope(pts, "erank_uncentered", args.seed)
                    i1_results[f"{cond}_ctx{ctx_l}"] = {
                        "condition": cond,
                        "context_len": ctx_l,
                        "first_token_ids_sample": trunc_main[ctx_l].first_token_ids[:5],
                        "slope_erank_centered": slope_c,
                        "slope_erank_uncentered": slope_u,
                        "points": [
                            {k: v for k, v in p.items() if not k.endswith("_per_doc")} for p in pts
                        ],
                        "_raw_points_c025_c1_c4": {
                            str(p["c"]): p["erank_centered_per_doc"]
                            for p in pts if any(abs(p["c"] - t) < 1e-6 for t in (0.25, 1.0, 4.0))
                        },
                        "_loss_by_c": {str(p["c"]): p["loss"]["estimate"] for p in pts},
                    }

        # I3, I4 (and I2, I5, I6 when not --route-only) on main models at longest context & main condition
        if model_id in MAIN_ROUTE_MODELS or args.route_only:
            trunc_main = build_left_truncation_inputs(
                main_docs, tok, [eval_len], first_token_condition=main_cond, anchor_end=eval_len, domain=args.domain
            )
            trunc_ho = build_left_truncation_inputs(
                held_out_docs, tok, [eval_len], first_token_condition=main_cond, anchor_end=eval_len, domain="natural"
            )
            m_in = trunc_main[eval_len]
            h_in = trunc_ho[eval_len]

            for r_mode in ("I3", "I4"):
                pts = []
                for c_val in c_grid:
                    pt = _eval_condition_point(
                        harness, m_in, h_in,
                        ProbeIntervention(mode=r_mode, c=float(c_val), use_fast_path=False),
                        batch_size=args.batch_size, seed=args.seed, collect_attn_stats=True,
                    )
                    pts.append(pt)
                    table_rows.append(
                        {
                            "model_id": model_id, "intervention": r_mode, "condition": main_cond,
                            "context_len": eval_len, "c": c_val,
                            "erank_centered": pt["erank_centered"]["estimate"],
                            "erank_uncentered": pt["erank_uncentered"]["estimate"],
                            "loss": pt["loss"]["estimate"],
                        }
                    )
                route_results[r_mode] = {
                    "condition": main_cond,
                    "context_len": eval_len,
                    "slope_erank_centered": _fit_sweep_slope(pts, "erank_centered", args.seed),
                    "slope_erank_uncentered": _fit_sweep_slope(pts, "erank_uncentered", args.seed),
                    "points": [{k: v for k, v in p.items() if not k.endswith("_per_doc")} for p in pts],
                }

            if not args.route_only:
                # I2: layer thirds
                for grp in ("early", "middle", "late"):
                    lset = get_layer_third_indices(harness.n_layers, grp)
                    pts = []
                    for c_val in c_grid:
                        pt = _eval_condition_point(
                            harness, m_in, h_in,
                            ProbeIntervention(mode="I2", c=float(c_val), layer_subset=lset, use_fast_path=True),
                            batch_size=args.batch_size, seed=args.seed, collect_attn_stats=False,
                        )
                        pts.append(pt)
                    i2_results[grp] = {
                        "layers": sorted(lset),
                        "slope_erank_centered": _fit_sweep_slope(pts, "erank_centered", args.seed),
                        "points": [{k: v for k, v in p.items() if not k.endswith("_per_doc")} for p in pts],
                    }

                # I5: target shuffle at c=1 and c=4
                for c_val in (1.0, 4.0):
                    pt = _eval_condition_point(
                        harness, m_in, h_in,
                        ProbeIntervention(mode="I5", c=c_val, seed=args.seed, use_fast_path=False),
                        batch_size=args.batch_size, seed=args.seed, collect_attn_stats=True,
                    )
                    i5_results[f"c_{c_val}"] = {k: v for k, v in pt.items() if not k.endswith("_per_doc")}

                # I6: loss-matched controls (MLP scaling & relative residual noise) calibrated on held-out docs
                base_ho_loss = harness.run_pass(
                    h_in, ProbeIntervention(mode="none", use_fast_path=True),
                    batch_size=args.batch_size, collect_attn_stats=False, compute_ov_ratios=False,
                    capture_probe_residuals=False,
                )["probe_loss_mean"]

                i1_key = f"{main_cond}_ctx{eval_len}"
                i1_raw = i1_results[i1_key]["_raw_points_c025_c1_c4"]
                base_erank_docs = np.asarray(i1_raw.get("1.0", []), dtype=np.float64)
                n_boot = 1000 if n_docs >= 16 else 200

                for target_c in (0.25, 4.0):
                    t_ho_loss = harness.run_pass(
                        h_in, ProbeIntervention(mode="I1", c=target_c, use_fast_path=True),
                        batch_size=args.batch_size, collect_attn_stats=False, compute_ov_ratios=False,
                        capture_probe_residuals=False,
                    )["probe_loss_mean"]
                    i1_target_docs = np.asarray(i1_raw.get(str(target_c), []), dtype=np.float64)
                    i1_delta_boot = (
                        document_bootstrap_ci(i1_target_docs - base_erank_docs, n_resamples=n_boot, seed=args.seed)
                        if (i1_target_docs.size and base_erank_docs.size)
                        else {"defined": False}
                    )
                    for ctrl_kind in ("mlp", "noise"):
                        cal = calibrate_i6_control(
                            harness, h_in, target_loss=t_ho_loss, base_loss=base_ho_loss,
                            control_kind=ctrl_kind, batch_size=args.batch_size, seed=args.seed,
                        )
                        entry: dict[str, Any] = {
                            "target_c": target_c,
                            "condition": main_cond,
                            "context_len": eval_len,
                            "calibration": cal,
                        }
                        if cal["reachable"] and cal["param"] is not None:
                            interv = (
                                ProbeIntervention(mode="I6_mlp", mlp_scale=cal["param"], use_fast_path=True, seed=args.seed)
                                if ctrl_kind == "mlp"
                                else ProbeIntervention(mode="I6_noise", noise_sigma=cal["param"], use_fast_path=True, seed=args.seed)
                            )
                            pt_i6 = _eval_condition_point(
                                harness, m_in, h_in, interv,
                                batch_size=args.batch_size, seed=args.seed, collect_attn_stats=False,
                            )
                            i6_docs = np.asarray(pt_i6["erank_centered_per_doc"], dtype=np.float64)
                            i6_delta_boot = (
                                document_bootstrap_ci(i6_docs - base_erank_docs, n_resamples=n_boot, seed=args.seed)
                                if base_erank_docs.size
                                else {"defined": False}
                            )
                            entry["main_achieved_loss"] = pt_i6["loss"]
                            entry["main_target_i1_loss"] = i1_results[i1_key]["_loss_by_c"].get(str(target_c))
                            entry["erank_centered"] = pt_i6["erank_centered"]
                            entry["delta_erank_vs_c1"] = i6_delta_boot
                            entry["h1b_same_change_as_i1"] = check_h1b_i6_same_change(i1_delta_boot, i6_delta_boot)
                        i6_results[f"{ctrl_kind}_c{target_c}"] = entry

        # Clean internal helper fields from i1_results
        for v in i1_results.values():
            v.pop("_raw_points_c025_c1_c4", None)
            v.pop("_loss_by_c", None)

        # Hypothesis decisions (H1b & H1c)
        h1b_decision: dict[str, Any] = {"evaluated": False}
        if not args.route_only:
            k_main = f"{main_cond}_ctx{eval_len}"
            sl = i1_results[k_main]["slope_erank_centered"]
            pos_slope = bool(sl["defined"] and sl["ci_low"] is not None and sl["ci_low"] > 0.0)
            i6_matched_any = any(
                v.get("h1b_same_change_as_i1", {}).get("same_change", False)
                for v in i6_results.values()
            )
            h1b_decision = {
                "evaluated": True,
                "positive_i1_slope": pos_slope,
                "i6_produces_same_change": bool(i6_matched_any),
                "supported": bool(pos_slope and not i6_matched_any),
                "falsified": bool((not pos_slope) or i6_matched_any),
            }

        h1c_decision: dict[str, Any] = {"evaluated": False}
        if "I3" in route_results:
            sl3 = route_results["I3"]["slope_erank_centered"]
            sl4 = route_results["I4"]["slope_erank_centered"]
            i3_pos = bool(sl3["defined"] and sl3["ci_low"] is not None and sl3["ci_low"] > 0.0)
            i4_pos = bool(sl4["defined"] and sl4["ci_low"] is not None and sl4["ci_low"] > 0.0)
            # Audit v3 §3: falsified if I3 slope CI includes 0 OR lies below 0
            h1c_decision = {
                "evaluated": True,
                "i3_positive_excludes_zero": i3_pos,
                "i4_positive_excludes_zero": i4_pos,
                "supported": i3_pos,
                "falsified": bool(sl3["defined"] and not i3_pos),
                "sink_mediated_pattern": bool((not i3_pos) and i4_pos),
            }

        tables = write_table_parquet_and_csv(pd.DataFrame(table_rows), args.output_dir / f"e2b_{suffix}_table")
        payload = {
            "experiment": "E2b",
            "model_id": model_id,
            "revision": "main",
            "commit_sha": commit_sha,
            "tier": args.tier,
            "phase0_gates_checked": gate_data is not None,
            "domain": args.domain,
            "exploratory": bool(args.domain != "natural"),
            "route_only": bool(args.route_only),
            "n_docs": n_docs,
            "n_held_out": tier.n_held_out,
            "eval_length": eval_len,
            "main_first_token": main_cond,
            "c_grid": c_grid,
            "timestamp": utc_now_iso(),
            "git_commit": get_git_commit(),
            "decision_rules_config": rules.to_dict(),
            "I1": i1_results,
            "I2": i2_results,
            "route_I3_I4": route_results,
            "I5": i5_results,
            "I6": i6_results,
            "h1b_decision": h1b_decision,
            "h1c_decision": h1c_decision,
            "tables": tables,
        }
        write_json_atomic(out_path, payload)
        summary_models.append({"model_id": model_id, "h1b": h1b_decision, "h1c": h1c_decision})
        del harness, model, tok
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    write_json_atomic(
        args.output_dir / f"summary_{args.domain}{'_route_only' if args.route_only else ''}.json",
        {
            "experiment": "E2b",
            "tier": args.tier,
            "domain": args.domain,
            "route_only": bool(args.route_only),
            "n_docs": n_docs,
            "timestamp": utc_now_iso(),
            "git_commit": get_git_commit(),
            "models": summary_models,
        },
    )
    print(f"[E2b] Done ({len(summary_models)} models, tier={args.tier}, route_only={args.route_only}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
