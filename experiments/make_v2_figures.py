"""Generate the 6 Neon Build Spec v2 figures from results/e1..e4/ with strict tier/n guards.

Guardrails (per user requirements & NEON_BUILD_SPEC.md):
- Every figure is labeled with its ``tier`` and sample size ``n``.
- Non-full outputs (``pilot`` or ``smoke``) are visibly stamped ``PILOT TIER — NOT FINAL``
  or ``SMOKE TIER — TEST ONLY``.
- Passing ``--final`` raises a ``ValueError`` if ANY input result file has ``tier != "full"``.
- Tested end-to-end on smoke-tier output.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the 6 Aligned v6 figures.")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--output-dir", type=Path, default=Path("figures/v2"))
    parser.add_argument(
        "--primary-model",
        default="EleutherAI/pythia-160m",
        help="Primary model_id used for single-model Figures 3–6.",
    )
    parser.add_argument(
        "--final",
        action="store_true",
        help="Require all 6 figures present and all input JSONs to be tier=='full' (raises ValueError otherwise).",
    )
    return parser.parse_args(argv)


def _check_tier_guard(tier: str, require_final: bool, source_name: str) -> str:
    if require_final and tier != "full":
        raise ValueError(
            f"Refusing to label non-full tier output as final: {source_name} has tier='{tier}'."
        )
    if tier == "full":
        return "FULL TIER"
    if tier == "pilot":
        return "PILOT TIER — NOT FINAL"
    return "SMOKE TIER — TEST ONLY"


def _stamp_tier_and_n(fig: Any, tier: str, n_label: str, require_final: bool, source_name: str) -> None:
    banner = _check_tier_guard(tier, require_final, source_name)
    color = "#222222" if tier == "full" else "#b91c1c"
    fig.text(
        0.99,
        0.01,
        f"{banner} | {n_label}",
        ha="right",
        va="bottom",
        fontsize=8,
        fontweight="bold",
        color=color,
    )


def _select_and_verify_primary_file(
    files: list[Path],
    primary_model: str,
    require_final: bool,
    prefer_non_route_only: bool = False,
) -> tuple[Path, dict[str, Any]]:
    """G10: Verify tier across EVERY file in `files` and select matching primary model explicitly."""
    if not files:
        raise ValueError("No files passed to _select_and_verify_primary_file")
    loaded: list[tuple[Path, dict[str, Any]]] = []
    for fp in files:
        d = json.loads(fp.read_text(encoding="utf-8"))
        _check_tier_guard(str(d.get("tier", "unknown")), require_final, str(fp))
        loaded.append((fp, d))

    matches = [(fp, d) for fp, d in loaded if d.get("model_id") == primary_model]
    if matches:
        if prefer_non_route_only:
            full_matches = [(fp, d) for fp, d in matches if not d.get("route_only", False)]
            if full_matches:
                return full_matches[0]
        return matches[0]
    if require_final:
        raise ValueError(
            f"Primary model '{primary_model}' not found among {[str(fp) for fp, _ in loaded]}."
        )
    return loaded[0]


def build_all_figures(
    results_dir: Path,
    output_dir: Path,
    require_final: bool = False,
    primary_model: str = "EleutherAI/pythia-160m",
) -> dict[str, Any]:
    """Generate Figures 1–6 from E1–E4 JSON outputs and return metadata manifest."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    output_dir.mkdir(parents=True, exist_ok=True)
    generated: dict[str, Any] = {}

    # Figure 1: E1 simulated content entropy and effective rank vs temperature (sigma)
    e1_path = results_dir / "e1" / "e1_results.json"
    if e1_path.exists():
        e1 = json.loads(e1_path.read_text(encoding="utf-8"))
        tier = str(e1["tier"])
        _check_tier_guard(tier, require_final, str(e1_path))
        df1 = pd.DataFrame(e1["curve_rows"])
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
        for (init_m, n_tok), grp in df1.groupby(["init_mode", "n_tokens"]):
            grp = grp.sort_values("sigma_layer0_mean")
            axes[0].plot(grp["sigma_layer0_mean"], grp["content_entropy_layer0_mean"], marker="o", label=f"{init_m}, n={n_tok}")
            axes[1].plot(grp["sigma_layer0_mean"], grp["erank_non_bos_final_mean"], marker="o", label=f"{init_m}, n={n_tok}")
        axes[0].set_xscale("log")
        axes[1].set_xscale("log")
        axes[0].set_xlabel("Layer-0 Logit Spread $\\sigma$")
        axes[0].set_ylabel("Content Entropy $h$")
        axes[0].set_title("E1: Content Entropy vs. Temperature")
        axes[1].set_xlabel("Layer-0 Logit Spread $\\sigma$")
        axes[1].set_ylabel("Layer-L Non-BOS Effective Rank")
        axes[1].set_title("E1: Final Effective Rank vs. Temperature")
        axes[0].legend(fontsize=7)
        axes[1].legend(fontsize=7)
        fig.suptitle(f"Figure 1 — E1 Discrete-Layer Sphere Reference (tier={tier}, seeds={e1['n_seeds']})")
        _stamp_tier_and_n(fig, tier, f"n_seeds={e1['n_seeds']}", require_final, str(e1_path))
        fig.tight_layout(rect=[0, 0.04, 1, 0.94])
        p1 = output_dir / "fig1_e1_theory_reference.png"
        fig.savefig(p1, dpi=150)
        plt.close(fig)
        generated["fig1"] = {"path": str(p1), "tier": tier, "n": e1["n_seeds"]}

    # Figure 2: E2a distribution of gamma over heads per model with per-run finite-size references
    e2a_files = sorted((results_dir / "e2a").glob("e2a_*_natural.json")) if (results_dir / "e2a").exists() else []
    if e2a_files:
        fig, ax = plt.subplots(figsize=(8.5, 4.5))
        tiers_seen: set[str] = set()
        n_docs_seen: set[int] = set()
        x_labels = []
        for idx, fp in enumerate(e2a_files):
            d = json.loads(fp.read_text(encoding="utf-8"))
            t_cur = str(d["tier"])
            n_cur = int(d["n_docs"])
            _check_tier_guard(t_cur, require_final, str(fp))
            tiers_seen.add(t_cur)
            n_docs_seen.add(n_cur)
            mc = d["main_first_token"]
            cond_d = d["conditions"][mc]
            est = cond_d["median_gamma_non_positional"]
            pos_est = cond_d["median_gamma_positional_only"]
            refs = cond_d["finite_size_gamma_refs"]
            x_labels.append(f"{d['model_id'].split('/')[-1]}\n({mc})")
            if est.get("defined"):
                ax.errorbar(
                    idx - 0.1, est["estimate"],
                    yerr=[[est["estimate"] - est["ci_low"]], [est["ci_high"] - est["estimate"]]],
                    fmt="o", color="#1d4ed8", capsize=4, label="Non-positional" if idx == 0 else None,
                )
            if pos_est.get("defined"):
                ax.plot(idx + 0.1, pos_est["estimate"], "s", color="#ea580c", label="Positional" if idx == 0 else None)
            if refs.get("defined"):
                ax.hlines(refs["gaussian_gamma_mean"], idx - 0.35, idx + 0.35, colors="#059669", linestyles="--", label="Finite-size Gaussian ref" if idx == 0 else None)
                ax.hlines(refs["fixed_gap_gamma"], idx - 0.35, idx + 0.35, colors="#7c3aed", linestyles=":", label="Finite-size fixed-gap ref" if idx == 0 else None)
        tier = "full" if tiers_seen == {"full"} else ("pilot" if "pilot" in tiers_seen else sorted(tiers_seen)[0])
        n_docs = min(n_docs_seen)
        n_label = f"n={n_docs} docs" if len(n_docs_seen) == 1 else f"n={min(n_docs_seen)}..{max(n_docs_seen)} docs"
        ax.axhline(0.0, color="#666666", linewidth=0.8)
        ax.set_xticks(range(len(x_labels)))
        ax.set_xticklabels(x_labels, fontsize=8)
        ax.set_ylabel("Scaling Exponent $\\gamma$")
        ax.set_title(f"Figure 2 — E2a Critical Scaling Exponent $\\gamma$ (tier={tier}, {n_label})")
        ax.legend(fontsize=7)
        _stamp_tier_and_n(fig, tier, n_label, require_final, str(e2a_files[0]))
        fig.tight_layout(rect=[0, 0.04, 1, 0.96])
        p2 = output_dir / "fig2_e2a_gamma_distribution.png"
        fig.savefig(p2, dpi=150)
        plt.close(fig)
        generated["fig2"] = {"path": str(p2), "tier": tier, "n": n_docs}

    # Figure 3: E2b effective rank vs ln(c) for I1, I3, I4 with I6 control
    e2b_files = sorted((results_dir / "e2b").glob("e2b_*_natural*.json")) if (results_dir / "e2b").exists() else []
    if e2b_files:
        fp3, d = _select_and_verify_primary_file(
            e2b_files, primary_model, require_final, prefer_non_route_only=True
        )
        tier = str(d["tier"])
        n_docs = int(d["n_docs"])
        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        mc = d["main_first_token"]
        k_i1 = f"{mc}_ctx{d['eval_length']}"
        if k_i1 in d.get("I1", {}):
            pts = d["I1"][k_i1]["points"]
            ax.plot([math.log(p["c"]) for p in pts], [p["erank_centered"]["estimate"] for p in pts], marker="o", label="I1 (All-layer)")
        for rmode in ("I3", "I4"):
            if rmode in d.get("route_I3_I4", {}):
                pts = d["route_I3_I4"][rmode]["points"]
                ax.plot([math.log(p["c"]) for p in pts], [p["erank_centered"]["estimate"] for p in pts], marker="s", label=f"{rmode}")
        for k6, v6 in d.get("I6", {}).items():
            if "erank_centered" in v6 and v6["erank_centered"].get("defined"):
                ax.scatter([math.log(v6["target_c"])], [v6["erank_centered"]["estimate"]], marker="x", s=60, label=f"I6 {k6}")
        ax.set_xlabel("$\\ln c$")
        ax.set_ylabel("Last-Layer Centered Effective Rank")
        ax.set_title(f"Figure 3 — E2b Effective Rank vs. $\\ln c$ ({d['model_id'].split('/')[-1]}, tier={tier}, n={n_docs})")
        ax.legend(fontsize=7)
        _stamp_tier_and_n(fig, tier, f"n={n_docs} docs", require_final, str(fp3))
        fig.tight_layout(rect=[0, 0.04, 1, 0.96])
        p3 = output_dir / "fig3_e2b_rank_vs_lnc.png"
        fig.savefig(p3, dpi=150)
        plt.close(fig)
        generated["fig3"] = {"path": str(p3), "tier": tier, "n": n_docs, "model_id": d["model_id"]}

    # Figure 4: E3 trajectories over training (median ln c_half, sink mass, value ratio)
    e3_files = sorted((results_dir / "e3").glob("e3_*.json")) if (results_dir / "e3").exists() else []
    if e3_files:
        fp4, d = _select_and_verify_primary_file(e3_files, primary_model, require_final)
        tier = str(d["tier"])
        n_docs = int(d["n_docs"])
        traj = d["conditions"]["TEXT"]["static_trajectory"]
        steps = [r["step"] for r in traj]
        med_lnc = [r["median_ln_c_half_nonpos"]["median"] for r in traj]
        sinks = [r["mean_sink_mass"] for r in traj]
        rhovs = [r["median_ov_value_ratio"] for r in traj]
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
        valid_pts = [(s, v) for s, v in zip(steps, med_lnc) if v is not None]
        if valid_pts:
            axes[0].plot([p[0] for p in valid_pts], [p[1] for p in valid_pts], marker="o", label="Median $\\ln c_{\\mathrm{half}}$")
        axes[0].axhline(0.0, color="#666666", linestyle="--", linewidth=0.8)
        axes[0].set_xlabel("Training Step")
        axes[0].set_ylabel("Median $\\ln c_{\\mathrm{half}}$")
        axes[0].set_title("E3: Distance to Entropy Transition (H2)")
        axes[1].plot(steps, sinks, marker="o", label="Mean Sink Mass")
        axes[1].plot(steps, rhovs, marker="s", label="Median OV Value Ratio $\\rho_V$")
        axes[1].set_xlabel("Training Step")
        axes[1].set_ylabel("Metric Value")
        axes[1].set_title("E3: Sink Mass & OV Value Ratio (D1)")
        axes[1].legend(fontsize=7)
        fig.suptitle(f"Figure 4 — E3 Training Trajectories ({d['model_id'].split('/')[-1]}, tier={tier}, n={n_docs})")
        _stamp_tier_and_n(fig, tier, f"n={n_docs} docs", require_final, str(fp4))
        fig.tight_layout(rect=[0, 0.04, 1, 0.94])
        p4 = output_dir / "fig4_e3_training_trajectories.png"
        fig.savefig(p4, dpi=150)
        plt.close(fig)
        generated["fig4"] = {"path": str(p4), "tier": tier, "n": n_docs, "model_id": d["model_id"]}

    # Figures 5 & 6: E4 rank loss vs ln(c) for B1/B2 and concentration vs mechanical null
    e4_files = sorted((results_dir / "e4").glob("e4_*.json")) if (results_dir / "e4").exists() else []
    if e4_files:
        fp5, d = _select_and_verify_primary_file(e4_files, primary_model, require_final)
        tier = str(d["tier"])
        n_docs = int(d["n_docs"])
        mc = d["main_first_token"]
        cd = d["conditions"][mc]
        c_vals = sorted(float(k) for k in cd["B1_by_c"].keys())
        ln_cs = [math.log(c) for c in c_vals]

        # Figure 5: Rank loss vs ln c for B1 & B2
        fig, ax = plt.subplots(figsize=(7.5, 4.2))
        ax.plot(ln_cs, [cd["B1_by_c"][str(c)]["rank_loss_raw"]["estimate"] for c in c_vals], marker="o", label="B1 (Mask & Renorm)")
        ax.plot(ln_cs, [cd["B2_by_c"][str(c)]["rank_loss_raw"]["estimate"] for c in c_vals], marker="s", label="B2 (Zero, No Renorm)")
        ax.axhline(0.0, color="#666666", linewidth=0.8)
        ax.set_xlabel("$\\ln c$")
        ax.set_ylabel("Last-Layer Effective Rank Loss")
        ax.set_title(f"Figure 5 — E4 Sink Ablation Rank Loss ({d['model_id'].split('/')[-1]}, tier={tier}, n={n_docs})")
        ax.legend(fontsize=8)
        _stamp_tier_and_n(fig, tier, f"n={n_docs} docs", require_final, str(fp5))
        fig.tight_layout(rect=[0, 0.04, 1, 0.96])
        p5 = output_dir / "fig5_e4_rank_loss_vs_lnc.png"
        fig.savefig(p5, dpi=150)
        plt.close(fig)
        generated["fig5"] = {"path": str(p5), "tier": tier, "n": n_docs, "model_id": d["model_id"]}

        # Figure 6: Concentration before/after ablation against mechanical null
        fig, ax = plt.subplots(figsize=(7.5, 4.2))
        obs = [cd["B1_by_c"][str(c)]["concentration_observed"]["estimate"] for c in c_vals]
        nul = [cd["B1_by_c"][str(c)]["concentration_mechanical_null"]["estimate"] for c in c_vals]
        ax.plot(ln_cs, obs, marker="o", label="Observed after B1")
        ax.plot(ln_cs, nul, marker="^", linestyle="--", label="Offline Mechanical Null")
        ax.set_xlabel("$\\ln c$")
        ax.set_ylabel("Content Column Concentration Index")
        ax.set_title(f"Figure 6 — E4 Concentration vs. Mechanical Null ({d['model_id'].split('/')[-1]}, tier={tier}, n={n_docs})")
        ax.legend(fontsize=8)
        _stamp_tier_and_n(fig, tier, f"n={n_docs} docs", require_final, str(fp5))
        fig.tight_layout(rect=[0, 0.04, 1, 0.96])
        p6 = output_dir / "fig6_e4_concentration_vs_null.png"
        fig.savefig(p6, dpi=150)
        plt.close(fig)
        generated["fig6"] = {"path": str(p6), "tier": tier, "n": n_docs, "model_id": d["model_id"]}

    if require_final:
        missing = [k for k in ("fig1", "fig2", "fig3", "fig4", "fig5", "fig6") if k not in generated]
        if missing:
            raise ValueError(
                f"Refusing --final figure build with missing inputs; missing figures: {missing}"
            )

    return generated


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    gen = build_all_figures(
        args.results_dir,
        args.output_dir,
        require_final=args.final,
        primary_model=args.primary_model,
    )
    print(f"[Figures] Generated {len(gen)} figures in {args.output_dir}: {sorted(gen.keys())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
