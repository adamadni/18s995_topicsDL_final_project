"""Experiment E1 CLI: Finite-size discrete-layer causal sphere reference curves (Neon Build Spec).

Produces reference curves (not hypothesis tests) in float64 using the exact same
``c_half`` and ``gamma`` code as E2a, plus exact fixed-gap root-find validation and
per-grid finite-size reference gamma values.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT / "experiments") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "experiments"))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Aligned v6 E1 discrete-layer causal sphere simulation."
    )
    parser.add_argument("--tier", choices=("smoke", "pilot", "full"), default="full")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=Path("results/e1"))
    parser.add_argument("--gates-path", type=Path, default=Path("results/phase0/gates.json"))
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    import numpy as np
    import pandas as pd

    from _v2_common import (
        assert_phase0_gates_passed,
        get_git_commit,
        utc_now_iso,
        write_json_atomic,
        write_table_parquet_and_csv,
    )
    from sdpa_dynamics.metrics import (
        C_GRID_25,
        compute_finite_size_gamma_refs,
        exact_fixed_gap_c_half,
        fixed_gap_entropy,
        interpolate_c_half,
        make_log_position_bins,
    )
    from sdpa_dynamics.theory_sim import (
        DiscreteSphereConfig,
        measure_discrete_sphere_gamma,
        run_discrete_sphere_sim,
    )

    gate_data = assert_phase0_gates_passed(
        args.tier, args.gates_path, experiment="E1"
    )

    out_dir: Path = args.output_dir
    out_json = out_dir / "e1_results.json"
    if args.resume and out_json.exists():
        print(f"[E1] Found existing {out_json}; skipping (--resume).")
        return 0

    # 1. Exact fixed-gap scalar root-find validation at i in {20, 100, 1500} (Audit #1)
    fg_validation: list[dict[str, Any]] = []
    for pos_i in (20, 100, 1500):
        exact_c = exact_fixed_gap_c_half(pos_i, gap=3.0, level=0.5)
        h_curve = fixed_gap_entropy(pos_i, gap=3.0, c=C_GRID_25)
        interp_c, flag = interpolate_c_half(h_curve, c_grid=C_GRID_25, level=0.5)
        rel_ln_err = abs(np.log(interp_c) - np.log(exact_c)) if interp_c is not None else float("inf")
        fg_validation.append(
            {
                "i": pos_i,
                "gap": 3.0,
                "exact_c_half": float(exact_c),
                "grid25_c_half": float(interp_c) if interp_c is not None else None,
                "flag": flag,
                "abs_ln_c_error": float(rel_ln_err),
                "within_3pct_ln_c": bool(rel_ln_err <= 0.03),
            }
        )

    # 2. Tier-scaled grid matching Aligned v6 E1 protocol + Owner Call #2 (20 seeds x >= 512 samples)
    if args.tier == "smoke":
        ns = [64]
        dims = [16]
        betas = np.geomspace(0.5, 32.0, 5).tolist()
        etas = [1.0]
        init_modes = ["uniform", "planted"]
        seeds = [args.seed]
        n_layers = 4
        ft_biases = [0.0, 4.0]
        max_rows_bin = 16
        mc_samples = 64
        mc_seeds = 2
    elif args.tier == "pilot":
        ns = [64, 256]
        dims = [16, 64]
        betas = np.geomspace(0.25, 256.0, 9).tolist()
        etas = [0.25, 1.0]
        init_modes = ["uniform", "clusters_8", "planted"]
        seeds = [args.seed + k for k in range(3)]
        n_layers = 12
        ft_biases = [0.0, 4.0, 8.0]
        max_rows_bin = 32
        mc_samples = 512
        mc_seeds = 20
    else:
        ns = [64, 256, 1024]
        dims = [16, 64, 256]
        betas = np.geomspace(0.25, 256.0, 16).tolist()
        etas = [0.25, 1.0]
        init_modes = ["uniform", "clusters_8", "planted"]
        seeds = [args.seed + k for k in range(5)]
        n_layers = 12
        ft_biases = [0.0, 4.0, 8.0]
        max_rows_bin = 64
        mc_samples = 512
        mc_seeds = 20

    # 3. Measure theory gamma per (n, d, init_mode) via shared c_half/gamma code
    gamma_records: list[dict[str, Any]] = []
    ref_gammas_by_n: dict[str, Any] = {}
    for n_tok in ns:
        bins = make_log_position_bins(n_tok, start=16, n_bins=12)
        sampled_bins = [np.arange(lo, hi, dtype=np.int64) for lo, hi in bins]
        ref_gammas_by_n[str(n_tok)] = compute_finite_size_gamma_refs(
            sampled_bins,
            c_grid=C_GRID_25,
            level=0.5,
            n_samples=mc_samples,
            n_seeds=mc_seeds,
            base_seed=args.seed,
        )
        for dim in dims:
            for init_mode in init_modes:
                g_res = measure_discrete_sphere_gamma(
                    n_tokens=n_tok,
                    dim=dim,
                    init_mode=init_mode,
                    seeds=seeds,
                    level=0.5,
                    max_rows_per_bin=max_rows_bin,
                    exclude_self_diag=False,
                )
                g_past = measure_discrete_sphere_gamma(
                    n_tokens=n_tok,
                    dim=dim,
                    init_mode=init_mode,
                    seeds=seeds,
                    level=0.5,
                    max_rows_per_bin=max_rows_bin,
                    exclude_self_diag=True,
                )
                gamma_records.append(
                    {
                        "n_tokens": n_tok,
                        "dim": dim,
                        "init_mode": init_mode,
                        "gamma": g_res["fit"]["gamma"],
                        "r2": g_res["fit"]["r2"],
                        "defined": g_res["fit"]["defined"],
                        "n_censored_low": g_res["fit"]["n_censored_low"],
                        "n_censored_high": g_res["fit"]["n_censored_high"],
                        "c_grid_range": g_res["c_grid_range"],
                        "gamma_strictly_past": g_past["fit"]["gamma"],
                        "r2_strictly_past": g_past["fit"]["r2"],
                    }
                )

    # 4. Sweep beta for rank and content entropy curves at layer n_layers
    curve_rows: list[dict[str, Any]] = []
    for n_tok in ns:
        for dim in dims:
            for eta in etas:
                for init_mode in init_modes:
                    for beta in betas:
                        eranks = []
                        eranks_128 = []
                        cos0s = []
                        sigmas = []
                        ents = []
                        for s in seeds:
                            cfg = DiscreteSphereConfig(
                                n_tokens=n_tok,
                                dim=dim,
                                n_layers=n_layers,
                                eta=eta,
                                beta=float(beta),
                                init_mode=init_mode,
                                first_token_value_mode="position",
                                first_token_key_bias=0.0,
                                seed=int(s),
                            )
                            sim = run_discrete_sphere_sim(cfg, compute_c_curve=False)
                            eranks.append(sim["erank_non_bos_final"])
                            eranks_128.append(sim["erank_probe128_final"])
                            cos0s.append(sim["cosine_to_first_final"])
                            sigmas.append(sim["sigma_layer0"])
                            ents.append(sim["content_entropy_layer0"])
                        curve_rows.append(
                            {
                                "n_tokens": int(n_tok),
                                "dim": int(dim),
                                "eta": float(eta),
                                "init_mode": init_mode,
                                "beta": float(beta),
                                "n_seeds": len(seeds),
                                "sigma_layer0_mean": float(np.mean(sigmas)),
                                "content_entropy_layer0_mean": float(np.mean(ents)),
                                "erank_non_bos_final_mean": float(np.mean(eranks)),
                                "erank_non_bos_final_sd": float(np.std(eranks, ddof=1)) if len(eranks) > 1 else 0.0,
                                "erank_probe128_final_mean": float(np.mean(eranks_128)),
                                "cosine_to_first_final_mean": float(np.mean(cos0s)),
                            }
                        )

    # 5. First-token sink variants (attraction vs no-op x key_bias)
    sink_variant_rows: list[dict[str, Any]] = []
    n_ref = ns[-1]
    d_ref = dims[min(1, len(dims) - 1)]
    for v_mode in ("position", "zero"):
        for k_bias in ft_biases:
            for beta in (2.0, 8.0, 32.0):
                eranks = []
                cos0s = []
                sinks = []
                for s in seeds:
                    cfg = DiscreteSphereConfig(
                        n_tokens=n_ref,
                        dim=d_ref,
                        n_layers=n_layers,
                        eta=1.0,
                        beta=float(beta),
                        init_mode="uniform",
                        first_token_value_mode=v_mode,
                        first_token_key_bias=float(k_bias),
                        seed=int(s),
                    )
                    sim = run_discrete_sphere_sim(cfg, compute_c_curve=False)
                    eranks.append(sim["erank_non_bos_final"])
                    cos0s.append(sim["cosine_to_first_final"])
                    sinks.append(sim["sink_mass_layer0"])
                sink_variant_rows.append(
                    {
                        "n_tokens": int(n_ref),
                        "dim": int(d_ref),
                        "first_token_value_mode": v_mode,
                        "first_token_key_bias": float(k_bias),
                        "beta": float(beta),
                        "n_seeds": len(seeds),
                        "erank_non_bos_final_mean": float(np.mean(eranks)),
                        "cosine_to_first_final_mean": float(np.mean(cos0s)),
                        "sink_mass_layer0_mean": float(np.mean(sinks)),
                    }
                )

    table_paths = write_table_parquet_and_csv(pd.DataFrame(curve_rows), out_dir / "e1_curves")
    payload = {
        "experiment": "E1",
        "role": "finite_size_theory_reference_not_hypothesis_test",
        "tier": args.tier,
        "phase0_gates_checked": gate_data is not None,
        "phase0_gates_path": str(args.gates_path) if gate_data is not None else None,
        "seed": int(args.seed),
        "n_seeds": len(seeds),
        "n_layers": int(n_layers),
        "timestamp": utc_now_iso(),
        "git_commit": get_git_commit(),
        "fixed_gap_root_find_validation": fg_validation,
        "finite_size_gamma_refs_by_n": ref_gammas_by_n,
        "theory_gamma_grid": gamma_records,
        "curve_rows": curve_rows,
        "first_token_variants": sink_variant_rows,
        "tables": table_paths,
    }
    write_json_atomic(out_json, payload)
    print(f"[E1] Wrote {out_json} ({len(curve_rows)} curve rows, {len(gamma_records)} gamma fits).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
