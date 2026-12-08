"""Experiment E3 CLI: Operating point across training checkpoints (tests H2 & D1).

Runs:
- Static pass across 21 Pythia-160M checkpoints + 10 replication checkpoints on Pythia-70M & 410M
  (``[0, 512, 1000, 2000, 4000, 8000, 16000, 32000, 64000, 143000]``).
- Auto-enables ``EleutherAI/pythia-160m-seed1`` and ``seed2`` static pass whenever CUDA is available
  (overridable via ``--include-seeds`` / ``--no-include-seeds``).
- Dynamic I1 pass across 8 Pythia-160M checkpoints.
- Evaluates H2 (censored-aware median ln c_half trajectory) and D1 (per-head lag t_S - t_V,
  threshold-free half-change lag, exact sign test, A4 non-sink comparison, A5 threshold sensitivity).
"""

from __future__ import annotations

import argparse
import gc
import math
import shutil
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT / "experiments") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "experiments"))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Neon Build Spec E3 (tests H2 & D1).")
    parser.add_argument("--tier", choices=("smoke", "pilot", "full"), default="full")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--max-rows-per-bin", type=int, default=None)
    parser.add_argument("--include-seeds", dest="include_seeds", action="store_true", default=None)
    parser.add_argument("--no-include-seeds", dest="include_seeds", action="store_false")
    parser.add_argument("--static-only", action="store_true", help="Skip 8-checkpoint dynamic I1 pass.")
    parser.add_argument("--prune-cache", action="store_true", help="Evict HF checkpoint files after probing.")
    parser.add_argument("--manifest-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/e3"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rules-config", type=Path, default=None, help="Optional JSON overriding S1/S2/S3/H2/D1 thresholds.")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--offline-smoke", action="store_true")
    return parser.parse_args(argv)


def _compute_d1_lags(
    steps: list[int],
    sink_traj: Any,  # (n_steps, n_heads_total)
    rho_v_traj: Any,  # (n_steps, n_heads_total)
    v_thresh: float = 0.7,
    s_thresh: float = 0.3,
    falsifier_max_violator_frac: float = 0.25,
    sign_test_alpha: float = 0.05,
    non_sink_max_v_drop_frac: float = 0.5,
) -> dict[str, Any]:
    """Compute D1 order-of-events lags (t_S - t_V), half-change lags, sign test, and A4 non-sink group."""
    import numpy as np

    from sdpa_dynamics.stats import exact_sign_test

    n_steps, n_heads = sink_traj.shape
    final_sink = sink_traj[-1]
    sink_heads = [h for h in range(n_heads) if float(final_sink[h]) > s_thresh]
    non_sink_heads = [h for h in range(n_heads) if float(final_sink[h]) <= s_thresh]

    lags: list[float] = []
    half_change_lags: list[float] = []
    n_falsifier_violators = 0
    n_multi_crossing = 0
    per_head_records: list[dict[str, Any]] = []

    for h in sink_heads:
        s_curve = sink_traj[:, h]
        v_curve = rho_v_traj[:, h]
        s_crossings = [idx for idx in range(n_steps) if float(s_curve[idx]) > s_thresh]
        v_crossings = [idx for idx in range(n_steps) if float(v_curve[idx]) < v_thresh]
        # Count transitions into/out of sink state (> s_thresh)
        above = s_curve > s_thresh
        transitions = int(np.sum(above[1:] != above[:-1]))
        if transitions > 1:
            n_multi_crossing += 1

        t_s = steps[s_crossings[0]] if s_crossings else None
        t_v = steps[v_crossings[0]] if v_crossings else None
        # Falsifier check: at first crossing of sink > s_thresh, is rho_V still >= v_thresh?
        if s_crossings and float(v_curve[s_crossings[0]]) >= v_thresh:
            n_falsifier_violators += 1

        lag = float(t_s - t_v) if (t_s is not None and t_v is not None) else None
        if lag is not None:
            lags.append(lag)

        # Threshold-free half-change step
        s_mid = 0.5 * (float(s_curve[0]) + float(s_curve[-1]))
        v_mid = 0.5 * (float(v_curve[0]) + float(v_curve[-1]))
        s_half_idx = next((idx for idx in range(n_steps) if float(s_curve[idx]) >= s_mid), n_steps - 1)
        v_half_idx = next((idx for idx in range(n_steps) if float(v_curve[idx]) <= v_mid), n_steps - 1)
        hc_lag = float(steps[s_half_idx] - steps[v_half_idx])
        half_change_lags.append(hc_lag)

        per_head_records.append(
            {
                "head_flat": int(h),
                "t_V": t_v,
                "t_S": t_s,
                "lag": lag,
                "half_change_lag": hc_lag,
                "rho_V_at_t_S": float(v_curve[s_crossings[0]]) if s_crossings else None,
                "multi_crossing": bool(transitions > 1),
            }
        )

    # A4: non-sink head comparison group (share whose rho_V drops below v_thresh)
    non_sink_v_drops = sum(1 for h in non_sink_heads if np.any(rho_v_traj[:, h] < v_thresh))
    frac_non_sink_v_drop = float(non_sink_v_drops / max(1, len(non_sink_heads)))
    frac_violators = float(n_falsifier_violators / max(1, len(sink_heads)))

    st_lag = exact_sign_test(lags)
    st_hc = exact_sign_test(half_change_lags)
    d1_falsified = bool(len(sink_heads) > 0 and frac_violators > float(falsifier_max_violator_frac))
    d1_supported = bool(
        (not d1_falsified)
        and st_lag["frac_positive_non_tied"] is not None
        and float(st_lag["frac_positive_non_tied"]) > 0.5
        and float(st_lag["p_value"]) < float(sign_test_alpha)
        and frac_non_sink_v_drop < float(non_sink_max_v_drop_frac)
    )
    return {
        "v_thresh": float(v_thresh),
        "s_thresh": float(s_thresh),
        "falsifier_max_violator_frac": float(falsifier_max_violator_frac),
        "sign_test_alpha": float(sign_test_alpha),
        "non_sink_max_v_drop_frac": float(non_sink_max_v_drop_frac),
        "n_sink_heads": len(sink_heads),
        "n_non_sink_heads": len(non_sink_heads),
        "n_multi_crossing_heads": int(n_multi_crossing),
        "n_falsifier_violators": int(n_falsifier_violators),
        "frac_falsifier_violators": frac_violators,
        "d1_falsified_gt_25pct": d1_falsified,
        "d1_falsified": d1_falsified,
        "d1_supported": d1_supported,
        "median_lag_steps": float(np.median(lags)) if lags else None,
        "sign_test_lag": st_lag,
        "median_half_change_lag_steps": float(np.median(half_change_lags)) if half_change_lags else None,
        "sign_test_half_change_lag": st_hc,
        "non_sink_frac_v_below_thresh": frac_non_sink_v_drop,
        "per_head": per_head_records,
    }


def _prune_hf_snapshot(model_id: str, revision: str) -> None:
    """Optionally evict a revision's cached weight blobs to keep disk bounded."""
    try:
        from huggingface_hub import scan_cache_dir

        cache_info = scan_cache_dir()
        for repo in cache_info.repos:
            if repo.repo_id == model_id:
                for rev in repo.revisions:
                    if rev.commit_hash == revision or revision in (rev.refs or ()):
                        if rev.snapshot_path.exists():
                            shutil.rmtree(rev.snapshot_path, ignore_errors=True)
    except Exception:
        pass


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    import numpy as np
    import pandas as pd
    import torch

    from _v2_common import (
        build_offline_smoke_model_and_tokenizer,
        get_git_commit,
        make_offline_smoke_docs,
        utc_now_iso,
        write_json_atomic,
        write_table_parquet_and_csv,
    )
    from sdpa_dynamics.data import (
        PYTHIA_E3_DYNAMIC_STEPS,
        PYTHIA_E3_MAIN_STEPS,
        PYTHIA_E3_REPLICATION_STEPS,
        TIER_CONFIGS,
        build_full_length_inputs,
        build_left_truncation_inputs,
        build_or_load_pile_manifest,
        select_split_docs,
        validate_eval_context_length,
    )
    from sdpa_dynamics.metrics import C_GRID_25, compute_probe_clustering, fit_c_half_and_gamma
    from sdpa_dynamics.probe_hf import (
        HFProbeHarness,
        ProbeIntervention,
        extract_qk_spectral_products,
        load_hf_model_fp32,
        resolve_device,
    )
    from sdpa_dynamics.stats import (
        censored_median,
        check_h2_bimodality,
        load_decision_rules,
        ols_slope_with_bootstrap,
    )

    tier = TIER_CONFIGS[args.tier]
    dev = resolve_device(args.device)
    rules = load_decision_rules(args.rules_config)
    include_seeds = args.include_seeds if args.include_seeds is not None else (dev.type == "cuda")
    max_rows_bin = args.max_rows_per_bin
    if max_rows_bin is None and dev.type == "cpu":
        max_rows_bin = 64

    if args.offline_smoke:
        docs = make_offline_smoke_docs(n_main=tier.n_main, n_held_out=tier.n_held_out, n_code=tier.n_code)
    else:
        docs, _ = build_or_load_pile_manifest(args.manifest_dir)

    main_docs = select_split_docs(docs, split="natural_main", limit=tier.n_main)
    held_out_docs = select_split_docs(docs, split="natural_held_out", limit=tier.n_held_out)

    if args.tier == "smoke":
        model_step_plan = [("EleutherAI/pythia-160m", [0, 1000, 143000], [0, 143000])]
    else:
        model_step_plan = [
            ("EleutherAI/pythia-160m", list(PYTHIA_E3_MAIN_STEPS), [] if args.static_only else list(PYTHIA_E3_DYNAMIC_STEPS)),
            ("EleutherAI/pythia-70m", list(PYTHIA_E3_REPLICATION_STEPS), []),
            ("EleutherAI/pythia-410m", list(PYTHIA_E3_REPLICATION_STEPS), []),
        ]
        if include_seeds:
            model_step_plan.append(("EleutherAI/pythia-160m-seed1", list(PYTHIA_E3_REPLICATION_STEPS), []))
            model_step_plan.append(("EleutherAI/pythia-160m-seed2", list(PYTHIA_E3_REPLICATION_STEPS), []))

    c_dyn_grid = np.geomspace(0.25, 4.0, 3 if args.tier == "smoke" else 9).tolist()
    all_model_summaries: dict[str, Any] = {}

    for model_id, static_steps, dynamic_steps in model_step_plan:
        short = model_id.split("/")[-1]
        out_path = args.output_dir / f"e3_{short}.json"
        if args.resume and out_path.exists():
            print(f"[E3] Resuming from existing {out_path}")
            continue

        cond_trajs: dict[str, Any] = {}
        table_rows: list[dict[str, Any]] = []
        eval_len = min(tier.max_len, 2048)
        validate_eval_context_length(model_id, eval_len)

        for cond in ("TEXT", "BOS"):
            # Only run BOS on main model (A3); size/seed replications run main condition TEXT
            if cond == "BOS" and model_id != "EleutherAI/pythia-160m":
                continue

            step_records: list[dict[str, Any]] = []
            sink_list: list[np.ndarray] = []
            rho_v_list: list[np.ndarray] = []
            dynamic_records: list[dict[str, Any]] = []

            for step in static_steps:
                rev = f"step{step}"
                if args.offline_smoke:
                    model, tok = build_offline_smoke_model_and_tokenizer(model_id, seed=args.seed + step)
                else:
                    model, tok = load_hf_model_fp32(model_id, revision=rev, attn_implementation="eager")

                harness = HFProbeHarness(model, device=dev)
                qk_spec = extract_qk_spectral_products(model)  # (L, H)
                prep = build_full_length_inputs(main_docs, tok, seq_len=eval_len, first_token_condition=cond)
                out = harness.run_pass(
                    prep,
                    intervention=ProbeIntervention(mode="none"),
                    batch_size=args.batch_size,
                    collect_attn_stats=True,
                    compute_c_curve=True,
                    c_grid=C_GRID_25,
                    max_rows_per_bin=max_rows_bin,
                    compute_ov_ratios=True,
                    capture_probe_residuals=False,
                )

                n_l, n_h = harness.n_layers, harness.n_heads
                cc0 = out["attn_stats"][0]["c_curve"]
                rc = cc0["bin_row_counts_per_doc"] * tier.n_main
                geom_i = np.exp(np.divide(cc0["bin_log_i_sum_per_doc"], np.maximum(cc0["bin_row_counts_per_doc"], 1)))
                last_bin = max([b for b in range(len(rc)) if rc[b] >= tier.min_bin_rows], default=len(rc) - 1)

                ln_chalf_nonpos: list[float | None] = []
                flags_nonpos: list[str] = []
                sinks_flat = np.zeros(n_l * n_h, dtype=np.float64)
                rhov_flat = np.zeros(n_l * n_h, dtype=np.float64)

                for l_i in range(n_l):
                    st = out["attn_stats"][l_i]
                    cc = st["c_curve"]
                    h_sum = cc["bin_h_sum"].sum(axis=0)
                    denom = np.maximum(rc, 1)
                    for h_i in range(n_h):
                        flat = l_i * n_h + h_i
                        s_m = float(st["sink_mass"][:, h_i].mean())
                        rv_m = float(out["ov_value_ratios"][l_i][:, h_i].mean())
                        sp_m = float(st["logit_spread"][:, h_i].mean())
                        pos_sh = float(st["fixed_offset_top1_share"][:, h_i].mean())
                        sinks_flat[flat] = s_m
                        rhov_flat[flat] = rv_m

                        fit = fit_c_half_and_gamma(
                            h_sum[h_i] / denom[:, None], geom_i, rc,
                            c_grid=C_GRID_25, level=0.5, min_rows=tier.min_bin_rows,
                        )
                        last_val = fit["ln_c_half_per_bin"][last_bin] if len(rc) > 0 else None
                        last_flg = fit["flags_per_bin"][last_bin] if len(rc) > 0 else "censored_high"
                        if last_flg == "dropped_min_rows":
                            last_flg = "censored_high"
                        if pos_sh <= float(rules.s1.positional_offset_share_threshold):
                            ln_chalf_nonpos.append(last_val)
                            flags_nonpos.append(last_flg)
                        table_rows.append(
                            {
                                "model_id": model_id, "step": step, "condition": cond,
                                "layer": l_i, "head": h_i, "sink_mass": s_m, "ov_value_ratio": rv_m,
                                "logit_spread": sp_m, "qk_spectral_product": float(qk_spec[l_i, h_i]),
                                "is_positional": bool(pos_sh > float(rules.s1.positional_offset_share_threshold)),
                                "last_bin_ln_c_half": last_val, "last_bin_flag": last_flg,
                                "gamma_05": fit["gamma"],
                            }
                        )

                cmed = censored_median(ln_chalf_nonpos, flags_nonpos)
                uncensored_ln_c = [float(v) for v, fl in zip(ln_chalf_nonpos, flags_nonpos) if fl == "ok" and v is not None]
                bimod = check_h2_bimodality(uncensored_ln_c, cfg=rules.h2_bimodality)
                sink_list.append(sinks_flat)
                rho_v_list.append(rhov_flat)
                step_records.append(
                    {
                        "step": int(step),
                        "revision": rev,
                        "probe_loss_mean": float(out["probe_loss_mean"]),
                        "median_ln_c_half_nonpos": cmed,
                        "h2_bimodality": bimod,
                        "mean_sink_mass": float(sinks_flat.mean()),
                        "median_ov_value_ratio": float(np.median(rhov_flat)),
                        "mean_logit_spread": float(np.mean([l["logit_spread"].mean() for l in out["attn_stats"]])),
                        "mean_qk_spectral_product": float(qk_spec.mean()),
                    }
                )

                # Dynamic I1 pass on selected checkpoints (main condition only)
                if cond == "TEXT" and step in dynamic_steps:
                    trunc_m = build_left_truncation_inputs(main_docs, tok, [eval_len], first_token_condition=cond)[eval_len]
                    trunc_h = build_left_truncation_inputs(held_out_docs, tok, [eval_len], first_token_condition=cond)[eval_len]
                    y_cols = []
                    erank_c1 = None
                    for c_val in c_dyn_grid:
                        interv = ProbeIntervention(mode="I1", c=float(c_val), use_fast_path=True)
                        gm = harness.estimate_global_means(trunc_h, intervention=interv, batch_size=args.batch_size, all_layers=False)
                        dout = harness.run_pass(
                            trunc_m, intervention=interv, batch_size=args.batch_size,
                            collect_attn_stats=False, compute_ov_ratios=False,
                            capture_probe_residuals=True, capture_all_layer_residuals=False,
                        )
                        cl = compute_probe_clustering(
                            dout["probe_residuals"][n_l - 1], dout["pos0_residuals"][n_l - 1],
                            global_mean=gm[n_l - 1], expected_rows=trunc_m.probe_len,
                        )
                        y_cols.append(np.asarray(cl["erank_centered_per_doc"], dtype=np.float64))
                        if abs(c_val - 1.0) < 1e-6:
                            erank_c1 = float(cl["erank_centered"])
                    y_mat = np.column_stack(y_cols)
                    slope_dyn = ols_slope_with_bootstrap(
                        np.log(np.asarray(c_dyn_grid)), y_mat,
                        n_resamples=1000 if tier.n_main >= 16 else 200, seed=args.seed,
                    )
                    dynamic_records.append(
                        {"step": int(step), "erank_centered_at_c1": erank_c1, "slope_vs_ln_c": slope_dyn}
                    )

                del harness, model, tok
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                if args.prune_cache and not args.offline_smoke:
                    _prune_hf_snapshot(model_id, rev)

            sink_arr = np.stack(sink_list, axis=0)
            rhov_arr = np.stack(rho_v_list, axis=0)
            d1_main = _compute_d1_lags(
                static_steps,
                sink_arr,
                rhov_arr,
                v_thresh=rules.d1.v_thresh,
                s_thresh=rules.d1.s_thresh,
                falsifier_max_violator_frac=rules.d1.falsifier_max_violator_frac,
                sign_test_alpha=rules.d1.sign_test_alpha,
                non_sink_max_v_drop_frac=rules.d1.non_sink_max_v_drop_frac,
            )
            d1_a5 = {
                f"v{vt}_s{st}": _compute_d1_lags(
                    static_steps,
                    sink_arr,
                    rhov_arr,
                    v_thresh=vt,
                    s_thresh=st,
                    falsifier_max_violator_frac=rules.d1.falsifier_max_violator_frac,
                    sign_test_alpha=rules.d1.sign_test_alpha,
                    non_sink_max_v_drop_frac=rules.d1.non_sink_max_v_drop_frac,
                )
                for vt in rules.d1.sensitivity_v_thresh
                for st in rules.d1.sensitivity_s_thresh
            }

            # H2 evaluation: step 1000 vs final checkpoint (configurable H2-bimodality & factor window)
            rec_1k = next((r for r in step_records if r["step"] == 1000), None)
            rec_end = step_records[-1]
            m_1k = rec_1k["median_ln_c_half_nonpos"]["median"] if rec_1k else None
            m_end = rec_end["median_ln_c_half_nonpos"]["median"]
            moved_toward_0 = (abs(m_end) < abs(m_1k)) if (m_1k is not None and m_end is not None) else None
            within_factor = (
                abs(m_end) <= math.log(float(rules.h2_bimodality.final_factor_of_c1))
                if (m_end is not None)
                else None
            )
            final_bimod = rec_end["h2_bimodality"]

            cond_trajs[cond] = {
                "steps": static_steps,
                "static_trajectory": step_records,
                "dynamic_i1_trajectory": dynamic_records,
                "h2_decision": {
                    "step1000_median_ln_c_half": m_1k,
                    "final_median_ln_c_half": m_end,
                    "moved_toward_zero": moved_toward_0,
                    "final_within_factor_of_2": within_factor,
                    "final_factor_threshold": float(rules.h2_bimodality.final_factor_of_c1),
                    "final_bimodality": final_bimod,
                    "whole_model_applicable": bool(not final_bimod["is_bimodal"]),
                    "supported": bool((not final_bimod["is_bimodal"]) and moved_toward_0 and within_factor),
                },
                "d1_primary": d1_main,
                "d1_a5_sensitivity": d1_a5,
            }

        tables = write_table_parquet_and_csv(pd.DataFrame(table_rows), args.output_dir / f"e3_{short}_heads")
        payload = {
            "experiment": "E3",
            "model_id": model_id,
            "tier": args.tier,
            "n_docs": tier.n_main,
            "eval_length": eval_len,
            "include_seeds": bool(include_seeds),
            "timestamp": utc_now_iso(),
            "git_commit": get_git_commit(),
            "decision_rules_config": rules.to_dict(),
            "conditions": cond_trajs,
            "tables": tables,
        }
        write_json_atomic(out_path, payload)
        all_model_summaries[model_id] = {
            "h2": cond_trajs["TEXT"]["h2_decision"],
            "d1_falsified": cond_trajs["TEXT"]["d1_primary"]["d1_falsified"],
            "d1_median_lag": cond_trajs["TEXT"]["d1_primary"]["median_lag_steps"],
        }

    write_json_atomic(
        args.output_dir / "summary.json",
        {
            "experiment": "E3",
            "tier": args.tier,
            "n_docs": tier.n_main,
            "include_seeds": bool(include_seeds),
            "timestamp": utc_now_iso(),
            "git_commit": get_git_commit(),
            "models": all_model_summaries,
        },
    )
    print(f"[E3] Done ({len(all_model_summaries)} models, tier={args.tier}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
