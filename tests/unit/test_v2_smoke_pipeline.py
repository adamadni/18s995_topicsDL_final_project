"""End-to-end smoke-tier test for run_e1..e4, make_v2_figures.py (including --final guard), and verify_citations.py."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def _run_py(script: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(script), *args],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )


def test_all_v2_clis_help_fast() -> None:
    """Every new v2 CLI must return --help with exit code 0 cleanly."""
    for name in (
        "run_phase0_gates.py",
        "run_e1.py",
        "run_e2a.py",
        "run_e2b.py",
        "run_e3.py",
        "run_e4.py",
        "make_v2_figures.py",
        "verify_citations.py",
    ):
        proc = _run_py(REPO_ROOT / "experiments" / name, "--help")
        assert proc.returncode == 0, f"{name} --help failed:\n{proc.stderr}"


def test_v2_smoke_pipeline_and_figures_final_guard(tmp_path: Path) -> None:
    """Run E1–E4 at --tier smoke (--offline-smoke), build all 6 figures, and verify --final rejects non-full output."""
    res_dir = tmp_path / "results"
    fig_dir = tmp_path / "figures"

    # E1 smoke
    p1 = _run_py(REPO_ROOT / "experiments" / "run_e1.py", "--tier", "smoke", "--output-dir", str(res_dir / "e1"))
    assert p1.returncode == 0, p1.stderr
    assert (res_dir / "e1" / "e1_results.json").exists()

    # E2a smoke (offline tiny model)
    p2a = _run_py(
        REPO_ROOT / "experiments" / "run_e2a.py",
        "--tier", "smoke", "--offline-smoke", "--device", "cpu",
        "--models", "EleutherAI/pythia-160m",
        "--output-dir", str(res_dir / "e2a"),
    )
    assert p2a.returncode == 0, p2a.stderr
    e2a_json = json.loads((res_dir / "e2a" / "e2a_pythia-160m_natural.json").read_text())
    assert e2a_json["conditions"]["TEXT"]["controls"]["A1_left_truncation"]["defined"] is False

    # E2b smoke (normal + --route-only)
    p2b = _run_py(
        REPO_ROOT / "experiments" / "run_e2b.py",
        "--tier", "smoke", "--offline-smoke", "--device", "cpu",
        "--models", "EleutherAI/pythia-160m",
        "--output-dir", str(res_dir / "e2b"),
    )
    assert p2b.returncode == 0, p2b.stderr
    p2b_ro = _run_py(
        REPO_ROOT / "experiments" / "run_e2b.py",
        "--tier", "smoke", "--offline-smoke", "--device", "cpu", "--route-only",
        "--output-dir", str(tmp_path / "results_ro" / "e2b"),
    )
    assert p2b_ro.returncode == 0, p2b_ro.stderr

    # E3 smoke
    p3 = _run_py(
        REPO_ROOT / "experiments" / "run_e3.py",
        "--tier", "smoke", "--offline-smoke", "--device", "cpu",
        "--output-dir", str(res_dir / "e3"),
    )
    assert p3.returncode == 0, p3.stderr

    # E4 smoke
    p4 = _run_py(
        REPO_ROOT / "experiments" / "run_e4.py",
        "--tier", "smoke", "--offline-smoke", "--device", "cpu",
        "--models", "EleutherAI/pythia-160m",
        "--output-dir", str(res_dir / "e4"),
    )
    assert p4.returncode == 0, p4.stderr

    # Figures script on smoke-tier output must produce all 6 PNGs
    pf = _run_py(
        REPO_ROOT / "experiments" / "make_v2_figures.py",
        "--results-dir", str(res_dir),
        "--output-dir", str(fig_dir),
    )
    assert pf.returncode == 0, pf.stderr
    expected_figs = (
        "fig1_e1_theory_reference.png",
        "fig2_e2a_gamma_distribution.png",
        "fig3_e2b_rank_vs_lnc.png",
        "fig4_e3_training_trajectories.png",
        "fig5_e4_rank_loss_vs_lnc.png",
        "fig6_e4_concentration_vs_null.png",
    )
    for fn in expected_figs:
        fp = fig_dir / fn
        assert fp.exists() and fp.stat().st_size > 1000, f"Missing or tiny figure {fn}"

    # Strict publication guard: --final MUST fail on smoke/pilot outputs!
    pf_final = _run_py(
        REPO_ROOT / "experiments" / "make_v2_figures.py",
        "--results-dir", str(res_dir),
        "--output-dir", str(fig_dir),
        "--final",
    )
    assert pf_final.returncode != 0
    assert "Refusing to label non-full tier output as final" in pf_final.stderr


def test_verify_citations_extractor() -> None:
    """Verify arXiv ID extraction helper in verify_citations.py offline."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("verify_citations", REPO_ROOT / "experiments" / "verify_citations.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    ids = mod.extract_arxiv_ids("See arXiv:2305.05465v2 and arXiv:2411.04990 and arXiv:2305.05465.")
    assert ids == ["2305.05465", "2411.04990"]


def test_g12_non_smoke_runs_refuse_without_passing_phase0_gates(tmp_path: Path) -> None:
    """G12: E1-E4 refuse to run at --tier pilot/--tier full unless passing results/phase0/gates.json exists."""
    exp_dir = str(REPO_ROOT / "experiments")
    if exp_dir not in sys.path:
        sys.path.insert(0, exp_dir)
    from _v2_common import assert_phase0_gates_passed

    missing_gates = tmp_path / "missing_gates.json"
    for cli in ("run_e1.py", "run_e2a.py", "run_e2b.py", "run_e3.py", "run_e4.py"):
        proc = _run_py(
            REPO_ROOT / "experiments" / cli,
            "--tier", "pilot",
            "--gates-path", str(missing_gates),
            "--output-dir", str(tmp_path / cli.replace(".py", "")),
        )
        assert proc.returncode != 0, f"{cli} unexpectedly ran without gates.json"
        assert "Phase 0 gates" in proc.stderr

    # Failing G0 / BOS reversal / smoke-tier gates files must all be rejected
    bad_g0 = tmp_path / "bad_g0.json"
    bad_g0.write_text(json.dumps({"metadata": {"tier": "pilot"}, "verdicts": {"G0_pass": False, "G1_branch": "pass_full_gpu_grid"}}))
    with pytest.raises(RuntimeError, match="Phase 0 G0 failed"):
        assert_phase0_gates_passed("full", bad_g0)

    bad_bos = tmp_path / "bad_bos.json"
    bad_bos.write_text(json.dumps({"metadata": {"tier": "pilot"}, "verdicts": {"G0_pass": True, "G1_branch": "bos_reversal_halt_owner_decision"}}))
    with pytest.raises(RuntimeError, match="Phase 0 G1 branch"):
        assert_phase0_gates_passed("full", bad_bos)

    smoke_gates = tmp_path / "smoke_gates.json"
    smoke_gates.write_text(json.dumps({"metadata": {"tier": "smoke"}, "verdicts": {"G0_pass": True, "G1_branch": "pass_full_gpu_grid"}}))
    with pytest.raises(RuntimeError, match="tier='smoke'"):
        assert_phase0_gates_passed("pilot", smoke_gates)


def test_g10_figures_explicit_primary_model_and_strict_final_guards(tmp_path: Path) -> None:
    """G10: make_v2_figures selects EleutherAI/pythia-160m ahead of alphabetical gpt2/seed1 and checks all files + missing figs."""
    exp_dir = str(REPO_ROOT / "experiments")
    if exp_dir not in sys.path:
        sys.path.insert(0, exp_dir)
    from make_v2_figures import build_all_figures

    rdir = tmp_path / "results"
    fdir = tmp_path / "figures"

    def _w(rel: str, data: dict) -> Path:
        p = rdir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(data), encoding="utf-8")
        return p

    _w("e1/e1_results.json", {
        "tier": "full",
        "n_seeds": 5,
        "curve_rows": [
            {"init_mode": "uniform", "n_tokens": 64, "sigma_layer0_mean": 1.0, "content_entropy_layer0_mean": 2.0, "erank_non_bos_final_mean": 10.0},
            {"init_mode": "uniform", "n_tokens": 64, "sigma_layer0_mean": 2.0, "content_entropy_layer0_mean": 1.0, "erank_non_bos_final_mean": 5.0},
        ],
    })
    _w("e2a/e2a_pythia-160m_natural.json", {
        "tier": "full", "n_docs": 128, "model_id": "EleutherAI/pythia-160m", "main_first_token": "TEXT",
        "conditions": {"TEXT": {
            "median_gamma_non_positional": {"defined": True, "estimate": 0.7, "ci_low": 0.6, "ci_high": 0.8},
            "median_gamma_positional_only": {"defined": False},
            "finite_size_gamma_refs": {"defined": True, "gaussian_gamma_mean": 0.225, "fixed_gap_gamma": 0.8},
        }},
    })
    for short, mid, tier_val in (("gpt2", "openai-community/gpt2", "full"), ("pythia-160m", "EleutherAI/pythia-160m", "full")):
        _w(f"e2b/e2b_{short}_natural.json", {
            "tier": tier_val, "n_docs": 128, "model_id": mid, "main_first_token": "TEXT", "eval_length": 512,
            "I1": {"TEXT_ctx512": {"points": [{"c": 0.5, "erank_centered": {"estimate": 10.0}}, {"c": 2.0, "erank_centered": {"estimate": 12.0}}]}},
            "route_I3_I4": {}, "I6": {},
        })
    for short, mid in (("pythia-160m-seed1", "EleutherAI/pythia-160m-seed1"), ("pythia-160m", "EleutherAI/pythia-160m")):
        _w(f"e3/e3_{short}.json", {
            "tier": "full", "n_docs": 128, "model_id": mid,
            "conditions": {"TEXT": {"static_trajectory": [
                {"step": 0, "median_ln_c_half_nonpos": {"median": 1.0}, "mean_sink_mass": 0.05, "median_ov_value_ratio": 1.0},
                {"step": 143000, "median_ln_c_half_nonpos": {"median": 0.2}, "mean_sink_mass": 0.5, "median_ov_value_ratio": 0.3},
            ]}},
        })
    for short, mid in (("gpt2", "openai-community/gpt2"), ("pythia-160m", "EleutherAI/pythia-160m")):
        _w(f"e4/e4_{short}.json", {
            "tier": "full", "n_docs": 128, "model_id": mid, "main_first_token": "TEXT",
            "conditions": {"TEXT": {
                "B1_by_c": {"1.0": {"rank_loss_raw": {"estimate": 1.0}, "concentration_observed": {"estimate": 0.5}, "concentration_mechanical_null": {"estimate": 0.4}}},
                "B2_by_c": {"1.0": {"rank_loss_raw": {"estimate": 0.2}}},
            }},
        })

    gen = build_all_figures(rdir, fdir, require_final=True)
    assert gen["fig3"]["model_id"] == "EleutherAI/pythia-160m"
    assert gen["fig4"]["model_id"] == "EleutherAI/pythia-160m"
    assert gen["fig5"]["model_id"] == "EleutherAI/pythia-160m"
    assert gen["fig6"]["model_id"] == "EleutherAI/pythia-160m"

    # Non-primary file at pilot tier must cause --final to fail
    gpt2_e2b = rdir / "e2b" / "e2b_gpt2_natural.json"
    d_bad = json.loads(gpt2_e2b.read_text(encoding="utf-8"))
    d_bad["tier"] = "pilot"
    gpt2_e2b.write_text(json.dumps(d_bad), encoding="utf-8")
    with pytest.raises(ValueError, match="non-full"):
        build_all_figures(rdir, fdir, require_final=True)

    # Restore full tier, delete E4 dir -> --final must fail due to missing figures
    d_bad["tier"] = "full"
    gpt2_e2b.write_text(json.dumps(d_bad), encoding="utf-8")
    for p in (rdir / "e4").glob("*.json"):
        p.unlink()
    with pytest.raises(ValueError, match="missing figures"):
        build_all_figures(rdir, fdir, require_final=True)

