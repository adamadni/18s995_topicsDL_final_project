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
