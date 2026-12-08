"""Experiment E2a CLI: Static temperature analysis and critical law (tests H1a).

Supports:
- ``--domain natural|code`` (Audit v2 §2.3; code domain labeled exploratory)
- Controls A1 (left-truncation), A2 (positional heads separated), A3 (random tokens),
  A4 (self key excluded), A5 (total vs. content entropy), A6 (BOS vs. TEXT),
  A7 (crossing levels 0.3, 0.5, 0.7), plus Layer-0 separate reporting and repeated-token edge case.
- Same-aggregation per-run finite-size gamma references (Audit v4 §3) stored next to every gamma.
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

DEFAULT_E2A_MODELS: tuple[str, ...] = (
    "EleutherAI/pythia-160m",
    "EleutherAI/pythia-70m",
    "EleutherAI/pythia-410m",
    "HuggingFaceTB/SmolLM2-135M",
    "marin-community/delphi-2e19-157Mparams-25.8Btokens",
    "openai-community/gpt2",
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Aligned v6 E2a (tests H1a).")
    parser.add_argument("--tier", choices=("smoke", "pilot", "full"), default="full")
    parser.add_argument("--models", nargs="+", default=list(DEFAULT_E2A_MODELS))
    parser.add_argument("--domain", choices=("natural", "code"), default="natural")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--max-rows-per-bin", type=int, default=None)
    parser.add_argument("--manifest-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/e2a"))
    parser.add_argument("--gates-path", type=Path, default=Path("results/phase0/gates.json"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rules-config", type=Path, default=None, help="Optional JSON overriding head_display/H2/H3/D1/D4 thresholds.")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--offline-smoke", action="store_true", help="Use tiny offline models for smoke tests.")
    return parser.parse_args(argv)


def _r2_log_predictor(y_ln_c_half: list[float], x_ln_pred: list[float]) -> float | None:
    import numpy as np

    if len(y_ln_c_half) < 3:
        return None
    y = np.asarray(y_ln_c_half, dtype=np.float64)
    x = np.asarray(x_ln_pred, dtype=np.float64)
    xc = x - x.mean()
    yc = y - y.mean()
    sxx = float(np.dot(xc, xc))
    syy = float(np.dot(yc, yc))
    if sxx <= 1e-15 or syy <= 1e-15:
        return None
    slope = float(np.dot(xc, yc) / sxx)
    intercept = float(y.mean() - slope * x.mean())
    ss_res = float(np.sum((y - (intercept + slope * x)) ** 2))
    return float(1.0 - ss_res / syy)


def _aggregate_e2a_pass(
    pass_out: dict[str, Any],
    min_bin_rows: int,
    c_grid: Any,
    seed: int,
    mc_samples: int = 512,
    mc_seeds: int = 20,
    curve_key: str = "bin_h_sum",
    positional_share_thresh: float = 0.5,
    sink_dominated_thresh: float = 0.9,
) -> dict[str, Any]:
    """Compute per-head c_half, gamma (levels 0.3/0.5/0.7), positional split, and document-bootstrap CI."""
    import numpy as np

    from sdpa_dynamics.metrics import compute_finite_size_gamma_refs, fit_c_half_and_gamma
    from sdpa_dynamics.stats import document_bootstrap_ci

    attn_stats = pass_out["attn_stats"]
    ov_ratios = pass_out["ov_value_ratios"]
    n_layers = len(attn_stats)
    n_docs = int(pass_out["n_docs"])
    n_heads = int(attn_stats[0]["sink_mass"].shape[1])

    cc0 = attn_stats[0]["c_curve"]
    row_counts_per_doc = cc0["bin_row_counts_per_doc"]  # (n_bins,)
    total_row_counts = row_counts_per_doc * n_docs
    log_i_per_doc = cc0["bin_log_i_sum_per_doc"]
    geom_i = np.exp(np.divide(log_i_per_doc, np.maximum(row_counts_per_doc, 1)))
    sampled_rows = cc0["bin_sampled_rows"]
    n_bins = len(sampled_rows)

    retained_mask = total_row_counts >= min_bin_rows
    retained_sampled_rows = [sampled_rows[b] for b in range(n_bins) if retained_mask[b]]

    # Same-aggregation per-run finite-size gamma references on EXACT retained bins (Audit v4 §3)
    finite_size_refs = compute_finite_size_gamma_refs(
        retained_sampled_rows,
        c_grid=c_grid,
        level=0.5,
        n_samples=mc_samples,
        n_seeds=mc_seeds,
        base_seed=seed,
    )

    head_rows: list[dict[str, Any]] = []
    # Keep per-doc curves for document-level bootstrap of median gamma over non-positional heads
    # Shape: (n_docs, n_layers * n_heads, n_bins, K)
    all_doc_h_sum = np.stack([attn_stats[l]["c_curve"][curve_key] for l in range(n_layers)], axis=1)
    # Reshape to (n_docs, L*H, n_bins, K)
    all_doc_h_sum = all_doc_h_sum.reshape(n_docs, n_layers * n_heads, n_bins, -1)

    non_pos_mask = np.zeros(n_layers * n_heads, dtype=bool)
    non_pos_no_sinkdom_mask = np.zeros(n_layers * n_heads, dtype=bool)
    non_pos_excl_l0_mask = np.zeros(n_layers * n_heads, dtype=bool)

    y_ln_chalf_last: list[float] = []
    x_ln_gauss_pred: list[float] = []
    x_ln_gap_pred: list[float] = []

    last_retained_bin = max([b for b in range(n_bins) if retained_mask[b]], default=n_bins - 1)
    last_i_geom = float(geom_i[last_retained_bin]) if n_bins > 0 else 16.0

    for l_idx in range(n_layers):
        st = attn_stats[l_idx]
        cc = st["c_curve"]
        h_sum_all = cc[curve_key].sum(axis=0)  # (H, n_bins, K)
        sp_sum_all = cc["bin_spread_sum"].sum(axis=0)  # (H, n_bins)
        gp_sum_all = cc["bin_gap_sum"].sum(axis=0)  # (H, n_bins)
        denom = np.maximum(total_row_counts, 1)

        for h_idx in range(n_heads):
            flat_idx = l_idx * n_heads + h_idx
            h_mean_bins = h_sum_all[h_idx] / denom[:, None]
            sp_mean_bins = sp_sum_all[h_idx] / denom
            gp_mean_bins = gp_sum_all[h_idx] / denom

            fits_by_level = {
                str(lvl): fit_c_half_and_gamma(
                    h_mean_bins, geom_i, total_row_counts, c_grid=c_grid, level=lvl, min_rows=min_bin_rows
                )
                for lvl in (0.3, 0.5, 0.7)
            }
            fit05 = fits_by_level["0.5"]

            sink_m = float(st["sink_mass"][:, h_idx].mean())
            pos_share = float(st["fixed_offset_top1_share"][:, h_idx].mean())
            is_positional = bool(pos_share > float(positional_share_thresh))
            is_sink_dom = bool(sink_m > float(sink_dominated_thresh))
            rho_v = float(ov_ratios[l_idx][:, h_idx].mean()) if ov_ratios else None

            if not is_positional:
                non_pos_mask[flat_idx] = True
                if not is_sink_dom:
                    non_pos_no_sinkdom_mask[flat_idx] = True
                if l_idx > 0:
                    non_pos_excl_l0_mask[flat_idx] = True

            last_ln_c = fit05["ln_c_half_per_bin"][last_retained_bin] if n_bins > 0 else None
            last_flag = fit05["flags_per_bin"][last_retained_bin] if n_bins > 0 else "dropped"
            last_sp = float(sp_mean_bins[last_retained_bin]) if n_bins > 0 else 0.0
            last_gp = float(gp_mean_bins[last_retained_bin]) if n_bins > 0 else 0.0

            if last_ln_c is not None and last_sp > 1e-8 and last_gp > 1e-8 and last_i_geom > 1.0:
                y_ln_chalf_last.append(float(last_ln_c))
                x_ln_gauss_pred.append(math.log(math.sqrt(2.0 * math.log(last_i_geom)) / last_sp))
                x_ln_gap_pred.append(math.log(math.log(last_i_geom) / last_gp))

            head_rows.append(
                {
                    "layer": int(l_idx),
                    "head": int(h_idx),
                    "is_layer0": bool(l_idx == 0),
                    "is_positional": is_positional,
                    "is_sink_dominated": is_sink_dom,
                    "sink_mass": sink_m,
                    "content_entropy": float(st["content_entropy"][:, h_idx].mean()),
                    "total_entropy": float(st["total_entropy"][:, h_idx].mean()),
                    "logit_spread": float(st["logit_spread"][:, h_idx].mean()),
                    "logit_gap": float(st["logit_gap"][:, h_idx].mean()),
                    "logit_excess_kurtosis": float(st["logit_excess_kurtosis"][:, h_idx].mean()),
                    "self_key_top1_share": float(st["self_key_top1_share"][:, h_idx].mean()),
                    "fixed_offset_top1_share": pos_share,
                    "ov_value_ratio": rho_v,
                    "last_bin_ln_c_half": last_ln_c,
                    "last_bin_flag": last_flag,
                    "gamma_05": fit05["gamma"],
                    "gamma_05_defined": fit05["defined"],
                    "gamma_05_reason": fit05["reason"],
                    "gamma_03": fits_by_level["0.3"]["gamma"],
                    "gamma_07": fits_by_level["0.7"]["gamma"],
                    "n_bins_retained": fit05["n_bins_retained"],
                    "n_bins_uncensored": fit05["n_bins_uncensored"],
                    "n_censored_low": fit05["n_censored_low"],
                    "n_censored_high": fit05["n_censored_high"],
                }
            )

    def _median_gamma_stat_for_subset(subset_mask: np.ndarray, level: float = 0.5):
        head_indices = np.where(subset_mask)[0]

        def _stat(doc_slice: np.ndarray) -> float:
            # doc_slice: (n_docs, L*H, n_bins, K)
            h_tot = doc_slice[:, head_indices, :, :].sum(axis=0)  # (M_heads, n_bins, K)
            denom = np.maximum(total_row_counts, 1)
            gammas: list[float] = []
            for m_i in range(h_tot.shape[0]):
                f = fit_c_half_and_gamma(
                    h_tot[m_i] / denom[:, None], geom_i, total_row_counts,
                    c_grid=c_grid, level=level, min_rows=min_bin_rows,
                )
                if f["defined"] and f["gamma"] is not None:
                    gammas.append(float(f["gamma"]))
            if not gammas:
                return float("nan")
            return float(np.median(gammas))

        return _stat

    n_boot = 1000 if n_docs >= 16 else 200
    boot_main = document_bootstrap_ci(
        all_doc_h_sum,
        stat_fn=_median_gamma_stat_for_subset(non_pos_mask, level=0.5),
        n_resamples=n_boot,
        seed=seed,
    )
    boot_no_sinkdom = document_bootstrap_ci(
        all_doc_h_sum,
        stat_fn=_median_gamma_stat_for_subset(non_pos_no_sinkdom_mask, level=0.5),
        n_resamples=n_boot,
        seed=seed + 1,
    )
    boot_excl_l0 = document_bootstrap_ci(
        all_doc_h_sum,
        stat_fn=_median_gamma_stat_for_subset(non_pos_excl_l0_mask, level=0.5),
        n_resamples=n_boot,
        seed=seed + 2,
    )
    boot_pos = document_bootstrap_ci(
        all_doc_h_sum,
        stat_fn=_median_gamma_stat_for_subset(~non_pos_mask, level=0.5),
        n_resamples=n_boot,
        seed=seed + 3,
    )

    non_pos_gammas = [r["gamma_05"] for r in head_rows if (not r["is_positional"] and r["gamma_05"] is not None)]
    n_non_pos = int(np.sum(non_pos_mask))
    n_censored_non_pos = n_non_pos - len(non_pos_gammas)
    frac_censored_non_pos = float(n_censored_non_pos / max(1, n_non_pos))

    h1a_excludes_zero = bool(
        boot_main["defined"] and boot_main["ci_low"] is not None and boot_main["ci_low"] > 0.0
    )
    fg_ref = finite_size_refs.get("fixed_gap_gamma")
    g_ref = finite_size_refs.get("gaussian_gamma_mean")

    return {
        "n_docs": n_docs,
        "n_layers": n_layers,
        "n_heads_per_layer": n_heads,
        "n_heads_total": n_layers * n_heads,
        "n_non_positional_heads": n_non_pos,
        "n_positional_heads": n_layers * n_heads - n_non_pos,
        "n_non_pos_uncensored_gamma": len(non_pos_gammas),
        "frac_non_pos_censored": frac_censored_non_pos,
        "stop_flag_over_half_censored": bool(frac_censored_non_pos > 0.5),
        "retained_bin_indices": [int(b) for b in range(n_bins) if retained_mask[b]],
        "retained_bin_geom_mean_i": [float(geom_i[b]) for b in range(n_bins) if retained_mask[b]],
        "finite_size_gamma_refs": finite_size_refs,
        "median_gamma_non_positional": boot_main,
        "iqr_gamma_non_positional": (
            float(np.percentile(non_pos_gammas, 75) - np.percentile(non_pos_gammas, 25))
            if non_pos_gammas
            else None
        ),
        "median_gamma_no_sink_dominated": boot_no_sinkdom,
        "median_gamma_excluding_layer0": boot_excl_l0,
        "median_gamma_positional_only": boot_pos,
        "predictor_r2_log_space": {
            "gaussian_sqrt_2lni_over_sigma": _r2_log_predictor(y_ln_chalf_last, x_ln_gauss_pred),
            "fixed_gap_lni_over_g": _r2_log_predictor(y_ln_chalf_last, x_ln_gap_pred),
            "n_heads_evaluated": len(y_ln_chalf_last),
        },
        "h1a_decision": {
            "supported_excludes_zero": h1a_excludes_zero,
            "falsified_includes_zero": bool(boot_main["defined"] and not h1a_excludes_zero),
            "finite_size_gaussian_in_ci": (
                bool(boot_main["ci_low"] <= g_ref <= boot_main["ci_high"])
                if (boot_main["defined"] and g_ref is not None)
                else None
            ),
            "finite_size_fixed_gap_in_ci": (
                bool(boot_main["ci_low"] <= fg_ref <= boot_main["ci_high"])
                if (boot_main["defined"] and fg_ref is not None)
                else None
            ),
        },
        "head_rows": head_rows,
    }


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
        build_full_length_inputs,
        build_left_truncation_inputs,
        build_or_load_pile_manifest,
        build_synthetic_inputs,
        canonicalize_model_id,
        resolve_pinned_revision,
        select_split_docs,
        validate_eval_context_length,
    )
    from sdpa_dynamics.metrics import C_GRID_25, compute_finite_size_gamma_refs, fit_c_half_and_gamma
    from sdpa_dynamics.probe_hf import HFProbeHarness, ProbeIntervention, load_hf_model_fp32, resolve_device
    from sdpa_dynamics.stats import load_decision_rules

    gate_data = assert_phase0_gates_passed(
        args.tier, args.gates_path, offline_smoke=args.offline_smoke
    )

    tier = TIER_CONFIGS[args.tier]
    dev = resolve_device(args.device)
    rules = load_decision_rules(args.rules_config)
    max_rows_bin = args.max_rows_per_bin
    if max_rows_bin is None and dev.type == "cpu":
        max_rows_bin = 64

    if args.offline_smoke:
        docs = make_offline_smoke_docs(n_main=tier.n_main, n_held_out=tier.n_held_out, n_code=tier.n_code)
    else:
        docs, _ = build_or_load_pile_manifest(args.manifest_dir)

    split_name = "natural_main" if args.domain == "natural" else "code"
    n_docs = tier.n_main if args.domain == "natural" else tier.n_code
    selected_docs = select_split_docs(docs, split=split_name, limit=n_docs)

    mc_samples = 64 if args.tier == "smoke" else 512
    mc_seeds = 2 if args.tier == "smoke" else 20

    summary_rows: list[dict[str, Any]] = []
    for raw_model_id in args.models:
        model_id = canonicalize_model_id(raw_model_id)
        spec = MODEL_SPECS.get(model_id)
        short = spec.short_name if spec else model_id.replace("/", "_")
        out_path = args.output_dir / f"e2a_{short}_{args.domain}.json"
        if args.resume and out_path.exists():
            print(f"[E2a] Resuming from existing {out_path}")
            continue

        eval_len = min(tier.max_len, spec.eval_max_length if spec else tier.max_len)
        validate_eval_context_length(model_id, eval_len)
        trunc_lens = tuple(t for t in tier.trunc_lengths if t <= eval_len)

        if args.offline_smoke:
            commit_sha = "offline-smoke"
            model, tok = build_offline_smoke_model_and_tokenizer(model_id, seed=args.seed)
        else:
            commit_sha = resolve_pinned_revision(model_id, "main")
            model, tok = load_hf_model_fp32(model_id, revision="main", attn_implementation="eager")

        harness = HFProbeHarness(model, device=dev)
        cond_results: dict[str, Any] = {}
        head_table_rows: list[dict[str, Any]] = []

        for cond in ("TEXT", "BOS"):
            prep = build_full_length_inputs(
                selected_docs, tok, seq_len=eval_len, first_token_condition=cond, domain=args.domain
            )
            pass_out = harness.run_pass(
                prep,
                intervention=ProbeIntervention(mode="none"),
                batch_size=args.batch_size,
                collect_attn_stats=True,
                compute_c_curve=True,
                c_grid=C_GRID_25,
                max_rows_per_bin=max_rows_bin,
                include_a4_no_self=(cond == (spec.main_first_token if spec else "TEXT")),
                include_a5_total=(cond == (spec.main_first_token if spec else "TEXT")),
                compute_ov_ratios=True,
                capture_probe_residuals=False,
            )
            agg = _aggregate_e2a_pass(
                pass_out,
                min_bin_rows=tier.min_bin_rows,
                c_grid=C_GRID_25,
                seed=args.seed,
                mc_samples=mc_samples,
                mc_seeds=mc_seeds,
                positional_share_thresh=rules.head_display.positional_offset_share_threshold,
                sink_dominated_thresh=rules.head_display.sink_dominated_threshold,
            )

            # A4 (no self) and A5 (total entropy) on main condition
            controls: dict[str, Any] = {}
            if cond == (spec.main_first_token if spec else "TEXT"):
                controls["A4_no_self"] = {
                    k: v
                    for k, v in _aggregate_e2a_pass(
                        pass_out, tier.min_bin_rows, C_GRID_25, args.seed, mc_samples, mc_seeds,
                        curve_key="bin_h_no_self_sum",
                        positional_share_thresh=rules.head_display.positional_offset_share_threshold,
                        sink_dominated_thresh=rules.head_display.sink_dominated_threshold,
                    ).items()
                    if k != "head_rows"
                }
                controls["A5_total_entropy"] = {
                    k: v
                    for k, v in _aggregate_e2a_pass(
                        pass_out, tier.min_bin_rows, C_GRID_25, args.seed, mc_samples, mc_seeds,
                        curve_key="bin_h_total_sum",
                        positional_share_thresh=rules.head_display.positional_offset_share_threshold,
                        sink_dominated_thresh=rules.head_display.sink_dominated_threshold,
                    ).items()
                    if k != "head_rows"
                }

                # A1: Left-truncation control (Audit v3 §5: undefined if < 3 truncation lengths)
                if len(trunc_lens) >= 3:
                    trunc_inputs = build_left_truncation_inputs(
                        selected_docs, tok, trunc_lens, first_token_condition=cond, domain=args.domain
                    )
                    # Collect probe-row response curves per truncation length
                    n_l, n_h = harness.n_layers, harness.n_heads
                    trunc_h_means = np.zeros((n_l, n_h, len(trunc_lens), len(C_GRID_25)), dtype=np.float64)
                    trunc_geom_i = np.zeros(len(trunc_lens), dtype=np.float64)
                    trunc_sampled_pos: list[np.ndarray] = []
                    for t_idx, T_val in enumerate(trunc_lens):
                        p_t = trunc_inputs[T_val]
                        probe_bin = [(p_t.probe_start, p_t.probe_end)]
                        po_t = harness.run_pass(
                            p_t,
                            intervention=ProbeIntervention(mode="none"),
                            batch_size=args.batch_size,
                            collect_attn_stats=True,
                            compute_c_curve=True,
                            c_grid=C_GRID_25,
                            pos_bins=probe_bin,
                            max_rows_per_bin=max_rows_bin,
                            compute_ov_ratios=False,
                            capture_probe_residuals=False,
                        )
                        cc_t = po_t["attn_stats"][0]["c_curve"]
                        rows_t = cc_t["bin_sampled_rows"][0]
                        trunc_sampled_pos.append(rows_t)
                        trunc_geom_i[t_idx] = float(np.exp(np.mean(np.log(rows_t.astype(np.float64)))))
                        tot_r = int(cc_t["bin_row_counts_per_doc"][0]) * n_docs
                        for l_i in range(n_l):
                            trunc_h_means[l_i, :, t_idx, :] = (
                                po_t["attn_stats"][l_i]["c_curve"]["bin_h_sum"].sum(axis=0)[:, 0, :] / max(1, tot_r)
                            )
                    a1_gammas = []
                    for l_i in range(n_l):
                        for h_i in range(n_h):
                            f_a1 = fit_c_half_and_gamma(
                                trunc_h_means[l_i, h_i], trunc_geom_i, np.full(len(trunc_lens), 10000),
                                c_grid=C_GRID_25, level=0.5, min_rows=1,
                            )
                            if f_a1["defined"] and f_a1["gamma"] is not None:
                                a1_gammas.append(float(f_a1["gamma"]))
                    controls["A1_left_truncation"] = {
                        "defined": bool(len(a1_gammas) > 0),
                        "trunc_lengths": list(trunc_lens),
                        "trunc_geom_mean_i": trunc_geom_i.tolist(),
                        "median_gamma": float(np.median(a1_gammas)) if a1_gammas else None,
                        "n_uncensored_heads": len(a1_gammas),
                        "finite_size_gamma_refs": compute_finite_size_gamma_refs(
                            trunc_sampled_pos, c_grid=C_GRID_25, level=0.5,
                            n_samples=mc_samples, n_seeds=mc_seeds, base_seed=args.seed,
                        ),
                    }
                else:
                    controls["A1_left_truncation"] = {
                        "defined": False,
                        "reason": "fewer_than_3_points",
                        "trunc_lengths": list(trunc_lens),
                        "median_gamma": None,
                    }

                # A3: Random tokens + repeated tokens (degenerate edge case) on natural domain
                if args.domain == "natural":
                    rand_prep = build_synthetic_inputs(
                        tok, "random_tokens", tier.n_random, eval_len, first_token_condition=cond, seed=args.seed
                    )
                    rand_out = harness.run_pass(
                        rand_prep, intervention=ProbeIntervention(mode="none"), batch_size=args.batch_size,
                        collect_attn_stats=True, compute_c_curve=True, c_grid=C_GRID_25,
                        max_rows_per_bin=max_rows_bin, compute_ov_ratios=False, capture_probe_residuals=False,
                    )
                    controls["A3_random_tokens"] = {
                        k: v
                        for k, v in _aggregate_e2a_pass(
                            rand_out, min_bin_rows=1 if args.tier == "smoke" else tier.min_bin_rows,
                            c_grid=C_GRID_25, seed=args.seed, mc_samples=mc_samples, mc_seeds=mc_seeds,
                        ).items()
                        if k != "head_rows"
                    }

                    rep_prep = build_synthetic_inputs(
                        tok, "repeated_token", tier.n_repeated, eval_len, first_token_condition=cond, seed=args.seed
                    )
                    rep_out = harness.run_pass(
                        rep_prep, intervention=ProbeIntervention(mode="none"), batch_size=args.batch_size,
                        collect_attn_stats=True, compute_c_curve=False, compute_ov_ratios=False,
                        capture_probe_residuals=False,
                    )
                    rep_spreads = [float(l["logit_spread"].mean()) for l in rep_out["attn_stats"]]
                    controls["repeated_token_degenerate"] = {
                        "n_seqs": tier.n_repeated,
                        "mean_logit_spread": float(np.mean(rep_spreads)),
                        "mean_sink_mass": float(np.mean([l["sink_mass"].mean() for l in rep_out["attn_stats"]])),
                        "note": "Degenerate-keys edge case; not used for gamma.",
                    }

            for hr in agg["head_rows"]:
                head_table_rows.append({"model_id": model_id, "condition": cond, "domain": args.domain, **hr})

            cond_results[cond] = {
                "first_token_ids_unique": sorted(set(prep.first_token_ids))[:10],
                "first_token_id_sample": prep.first_token_ids[:5],
                **{k: v for k, v in agg.items() if k != "head_rows"},
                "controls": controls,
            }

        tables = write_table_parquet_and_csv(
            pd.DataFrame(head_table_rows), args.output_dir / f"e2a_{short}_{args.domain}_heads"
        )
        payload = {
            "experiment": "E2a",
            "model_id": model_id,
            "revision": "main",
            "commit_sha": commit_sha,
            "tier": args.tier,
            "phase0_gates_checked": gate_data is not None,
            "domain": args.domain,
            "exploratory": bool(args.domain != "natural"),
            "n_docs": n_docs,
            "eval_length": eval_len,
            "main_first_token": spec.main_first_token if spec else "TEXT",
            "max_rows_per_bin": max_rows_bin,
            "timestamp": utc_now_iso(),
            "git_commit": get_git_commit(),
            "decision_rules_config": rules.to_dict(),
            "conditions": cond_results,
            "tables": tables,
        }
        write_json_atomic(out_path, payload)
        summary_rows.append(
            {
                "model_id": model_id,
                "domain": args.domain,
                "main_condition": payload["main_first_token"],
                "median_gamma": cond_results[payload["main_first_token"]]["median_gamma_non_positional"],
                "h1a_decision": cond_results[payload["main_first_token"]]["h1a_decision"],
                "finite_size_gamma_refs": cond_results[payload["main_first_token"]]["finite_size_gamma_refs"],
            }
        )
        del harness, model, tok
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    write_json_atomic(
        args.output_dir / f"summary_{args.domain}.json",
        {
            "experiment": "E2a",
            "tier": args.tier,
            "domain": args.domain,
            "n_docs": n_docs,
            "timestamp": utc_now_iso(),
            "git_commit": get_git_commit(),
            "models": summary_rows,
        },
    )
    print(f"[E2a] Done ({len(summary_rows)} models, tier={args.tier}, domain={args.domain}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
