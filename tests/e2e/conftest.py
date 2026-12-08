"""Shared E2E fixtures, resource guards, validation helpers, and contract adapters.

Kept free of top-level torch/numpy/sdpa_dynamics imports so pure-stdlib Tier 4
tests can collect and execute cleanly even in minimal environments.
"""

from __future__ import annotations

import json
import math
import os
import re
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any, Iterable

import pytest


# ---------------------------------------------------------------------------
# Pytest Configuration & Markers
# ---------------------------------------------------------------------------


def pytest_configure(config: pytest.Config) -> None:
    """Register custom E2E tier markers to prevent unknown-mark warnings."""
    config.addinivalue_line(
        "markers", "tier1: Tier 1 isolated happy-path feature contract tests"
    )
    config.addinivalue_line(
        "markers", "tier2: Tier 2 boundary, degeneracy, and error-handling tests"
    )
    config.addinivalue_line(
        "markers", "tier3: Tier 3 cross-feature pipelines and isolated CLI --quick tests"
    )
    config.addinivalue_line(
        "markers", "tier4: Tier 4 pure-stdlib research deliverable and artifact tests"
    )
    config.addinivalue_line(
        "markers", "tier5: Tier 5 white-box adversarial hardening and regression tests"
    )


# ---------------------------------------------------------------------------
# Session Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def project_root() -> Path:
    """Return the repository root containing PROJECT.md, src/, and experiments/."""
    return Path(__file__).resolve().parents[2]


@pytest.fixture(scope="session")
def repo_root(project_root: Path) -> Path:
    """Alias for project_root."""
    return project_root


@pytest.fixture(scope="session", autouse=True)
def configure_cpu_runtime() -> None:
    """Pin CPU threads to 2 and force headless matplotlib backend (CPU-only VM safety)."""
    os.environ["OMP_NUM_THREADS"] = "2"
    os.environ["MKL_NUM_THREADS"] = "2"
    os.environ["OPENBLAS_NUM_THREADS"] = "2"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["MPLBACKEND"] = "Agg"

    try:
        import torch

        torch.set_num_threads(2)
    except ImportError:
        # Pure-stdlib Tier 4 tests do not require torch.
        pass


# ---------------------------------------------------------------------------
# Strict JSON, Numeric, and Metric Validation Helpers
# ---------------------------------------------------------------------------

_NONFINITE_STRINGS = frozenset(
    {"nan", "inf", "-inf", "+inf", "infinity", "-infinity", "+infinity"}
)


def _reject_nonfinite_json_constant(token: str) -> Any:
    raise ValueError(f"Non-standard JSON constant encountered: {token!r}")


def load_json_strict(path: Path) -> Any:
    """Load JSON strictly, rejecting non-standard NaN/Infinity tokens."""
    text = path.read_text(encoding="utf-8")
    return json.loads(text, parse_constant=_reject_nonfinite_json_constant)


def _check_finite_recursive(obj: Any, path_ctx: str) -> None:
    if obj is None or isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        if not math.isfinite(obj):
            raise AssertionError(f"Non-finite numeric value at {path_ctx}: {obj!r}")
        return
    if isinstance(obj, str):
        if obj.strip().lower() in _NONFINITE_STRINGS:
            raise AssertionError(f"Non-finite string sentinel at {path_ctx}: {obj!r}")
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            if not isinstance(k, (str, int, float, bool)) and k is not None:
                raise AssertionError(
                    f"Non-JSON-serializable dict key at {path_ctx}: {type(k).__name__}"
                )
            _check_finite_recursive(v, f"{path_ctx}[{k!r}]")
        return
    if isinstance(obj, (list, tuple)):
        for idx, item in enumerate(obj):
            _check_finite_recursive(item, f"{path_ctx}[{idx}]")
        return

    type_name = f"{type(obj).__module__}.{type(obj).__name__}"
    raise AssertionError(
        f"Non-JSON-serializable object at {path_ctx}: {type_name}"
    )


def assert_finite_json_serializable(obj: Any, context: str = "root") -> None:
    """Assert that obj is strictly RFC-8259 JSON-serializable with zero NaN/Inf values."""
    _check_finite_recursive(obj, context)
    try:
        json.dumps(obj, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise AssertionError(
            f"Object at {context} failed strict JSON serialization: {exc}"
        ) from exc


def assert_valid_metric_dict(
    metrics: Any,
    expected_keys: Iterable[str],
    *,
    context: str = "metrics",
    allow_int_keys: Iterable[str] = (),
) -> None:
    """Assert metrics is a dict with all expected keys, finite plain floats, and valid JSON."""
    assert isinstance(metrics, dict), f"{context} must be dict, got {type(metrics).__name__}"
    expected_set = set(expected_keys)
    missing = expected_set - set(metrics.keys())
    assert not missing, f"{context} missing required keys: {sorted(missing)}"

    int_allowed = set(allow_int_keys)
    for k in expected_set:
        v = metrics[k]
        assert not isinstance(v, bool), f"{context}[{k!r}] must not be bool"
        if k in int_allowed:
            assert isinstance(v, (int, float)), (
                f"{context}[{k!r}] must be int/float, got {type(v).__name__}"
            )
        else:
            assert isinstance(v, float), (
                f"{context}[{k!r}] must be float, got {type(v).__name__}"
            )
        assert math.isfinite(float(v)), f"{context}[{k!r}] is not finite: {v!r}"

    assert_finite_json_serializable(metrics, context=context)


# ---------------------------------------------------------------------------
# Binary Figure Validation Helpers (PNG & PDF)
# ---------------------------------------------------------------------------


def assert_valid_png_file(
    path: Path, *, min_size: int = 1024, min_dim: int = 100
) -> None:
    """Verify a PNG file has valid signature, 13-byte IHDR chunk, dimensions >= min_dim, IEND trailer, and size."""
    assert path.is_file(), f"PNG file does not exist: {path}"
    size = path.stat().st_size
    assert size >= min_size, f"PNG file too small ({size} bytes < {min_size}): {path}"
    data = path.read_bytes()
    assert len(data) >= 24, f"PNG header truncated: {path}"
    header = data[:24]
    assert header[:8] == b"\x89PNG\r\n\x1a\n", f"Invalid PNG magic bytes in {path}"
    assert header[8:12] == b"\x00\x00\x00\x0d", f"Invalid PNG IHDR chunk length in {path}"
    assert header[12:16] == b"IHDR", f"Missing PNG IHDR chunk in {path}"
    width, height = struct.unpack(">II", header[16:24])
    assert width >= min_dim and height >= min_dim, (
        f"PNG dimensions too small ({width}x{height} < {min_dim}x{min_dim}): {path}"
    )
    assert b"IEND" in data[-32:], f"Missing PNG IEND trailer in {path}"


def assert_valid_png_files(
    fig_dir: Path, *, min_count: int = 1, min_size: int = 1024, min_dim: int = 100
) -> list[Path]:
    """Find and validate all PNG files recursively under fig_dir."""
    assert fig_dir.is_dir(), f"Figure directory does not exist: {fig_dir}"
    pngs = sorted(fig_dir.rglob("*.png"))
    assert len(pngs) >= min_count, (
        f"Expected at least {min_count} PNG file(s) in {fig_dir}, found {len(pngs)}"
    )
    for png in pngs:
        assert_valid_png_file(png, min_size=min_size, min_dim=min_dim)
    return pngs


def assert_valid_pdf_file(path: Path, *, min_size: int = 1024) -> None:
    """Verify a PDF file has %PDF- header, %%EOF trailer, and size >= min_size."""
    assert path.is_file(), f"PDF file does not exist: {path}"
    size = path.stat().st_size
    assert size >= min_size, f"PDF file too small ({size} bytes < {min_size}): {path}"
    data = path.read_bytes()
    assert data.startswith(b"%PDF-"), f"Invalid PDF header in {path}"
    assert b"%%EOF" in data[-2048:], f"Missing PDF %%EOF trailer in {path}"


# ---------------------------------------------------------------------------
# Experiment Output Summary & Directory Validators
# ---------------------------------------------------------------------------

_WALL_CLOCK_KEY_RE = re.compile(
    r"(wall|elapsed|duration|runtime|seconds|time_sec)", re.IGNORECASE
)
_TIMESTAMP_KEY_RE = re.compile(
    r"(?:^|_)(timestamp|created_at|utc_time|date|datetime)(?:$|_)", re.IGNORECASE
)
_SEED_KEY_RE = re.compile(r"seed", re.IGNORECASE)
_CONFIG_KEY_RE = re.compile(r"(config|args|params|settings)", re.IGNORECASE)


def _is_valid_seed_value(v: Any) -> bool:
    if isinstance(v, bool) or v is None:
        return False
    if isinstance(v, int):
        return True
    if isinstance(v, str):
        return len(v.strip()) > 0
    if isinstance(v, list):
        return len(v) > 0 and all(
            isinstance(x, int) and not isinstance(x, bool) for x in v
        )
    if isinstance(v, dict):
        return len(v) > 0 and all(_is_valid_seed_value(x) for x in v.values())
    return False


def _iter_dict_items_recursive(d: Any) -> Iterable[tuple[str, Any]]:
    if isinstance(d, dict):
        for k, v in d.items():
            if isinstance(k, str):
                yield k, v
            if isinstance(v, dict):
                yield from _iter_dict_items_recursive(v)


def assert_valid_summary_json(summary_path: Path) -> dict[str, Any]:
    """Validate an experiment suite summary.json against PROJECT.md Contract 5."""
    assert summary_path.is_file(), f"Missing summary.json: {summary_path}"
    assert summary_path.stat().st_size > 0, f"Empty summary.json: {summary_path}"

    data = load_json_strict(summary_path)
    assert isinstance(data, dict), f"{summary_path} top-level must be a JSON object"
    assert_finite_json_serializable(data, context=str(summary_path))

    assert "metadata" in data and isinstance(data["metadata"], dict), (
        f"{summary_path} missing required 'metadata' dict"
    )
    meta = data["metadata"]
    assert len(meta) > 0, f"{summary_path} 'metadata' dict is empty"

    items = list(_iter_dict_items_recursive(meta))
    has_timestamp = any(
        _TIMESTAMP_KEY_RE.search(k) and isinstance(v, str) and len(v.strip()) > 0
        for k, v in items
    )
    assert has_timestamp, (
        f"{summary_path} metadata missing non-empty timestamp field; keys={list(meta.keys())}"
    )

    has_seed = any(
        _SEED_KEY_RE.search(k) and _is_valid_seed_value(v) for k, v in items
    )
    assert has_seed, (
        f"{summary_path} metadata missing valid non-null seed field; keys={list(meta.keys())}"
    )

    has_wall_clock = any(
        _WALL_CLOCK_KEY_RE.search(k)
        and isinstance(v, (int, float))
        and not isinstance(v, bool)
        and math.isfinite(v)
        and v >= 0.0
        for k, v in items
    )
    assert has_wall_clock, (
        f"{summary_path} metadata missing non-negative finite wall-clock field; "
        f"keys={list(meta.keys())}"
    )

    has_config = any(
        _CONFIG_KEY_RE.search(k) and isinstance(v, dict) and len(v) > 0
        for k, v in items
    )
    assert has_config, (
        f"{summary_path} metadata missing non-empty config/args dict; keys={list(meta.keys())}"
    )

    non_meta_keys = set(data.keys()) - {"metadata"}
    assert len(non_meta_keys) >= 1, (
        f"{summary_path} contains only 'metadata' and no numerical results"
    )
    return data


def assert_all_dir_jsons_finite(out_dir: Path) -> list[Path]:
    """Assert every *.json file under out_dir parses strictly with zero NaN/Inf."""
    assert out_dir.is_dir(), f"Output directory does not exist: {out_dir}"
    json_files = sorted(out_dir.rglob("*.json"))
    assert len(json_files) >= 1, f"No JSON files found under {out_dir}"
    for jf in json_files:
        data = load_json_strict(jf)
        assert_finite_json_serializable(data, context=str(jf))
    return json_files


# ---------------------------------------------------------------------------
# Isolated Subprocess CLI Runner with Workspace Non-Mutation Guard
# ---------------------------------------------------------------------------


def snapshot_tree(path: Path) -> dict[str, tuple[int, int]]:
    """Return {rel_posix_path: (st_size, st_mtime_ns)} for all files under path."""
    if not path.exists():
        return {}
    snap: dict[str, tuple[int, int]] = {}
    for p in sorted(path.rglob("*")):
        if p.is_file():
            st = p.stat()
            snap[p.relative_to(path).as_posix()] = (st.st_size, st.st_mtime_ns)
    return snap


def run_cli_quick(
    project_root: Path,
    script_rel_path: str,
    tmp_path: Path,
    timeout_s: int = 90,
) -> tuple[subprocess.CompletedProcess[str], Path, Path]:
    """Run an experiment CLI in --quick mode writing strictly to tmp_path.

    Verifies zero mutation of repository results/ and figures/ directories.
    """
    script_path = project_root / script_rel_path
    assert script_path.is_file(), f"Experiment CLI script not found: {script_path}"

    before_results = snapshot_tree(project_root / "results")
    before_figures = snapshot_tree(project_root / "figures")

    out_dir = tmp_path / "results"
    fig_dir = tmp_path / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env.update(
        {
            "OMP_NUM_THREADS": "2",
            "MKL_NUM_THREADS": "2",
            "OPENBLAS_NUM_THREADS": "2",
            "TOKENIZERS_PARALLELISM": "false",
            "MPLBACKEND": "Agg",
        }
    )
    src_dir = str(project_root / "src")
    existing_pp = env.get("PYTHONPATH", "")
    if src_dir not in existing_pp.split(os.pathsep):
        env["PYTHONPATH"] = f"{src_dir}{os.pathsep}{existing_pp}" if existing_pp else src_dir

    cmd = [
        sys.executable,
        str(script_path),
        "--quick",
        "--output-dir",
        str(out_dir),
        "--fig-dir",
        str(fig_dir),
    ]
    proc = subprocess.run(
        cmd,
        cwd=str(project_root),
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout_s,
    )

    after_results = snapshot_tree(project_root / "results")
    after_figures = snapshot_tree(project_root / "figures")
    assert after_results == before_results, (
        f"CLI {script_rel_path} mutated repository results/ directory!"
    )
    assert after_figures == before_figures, (
        f"CLI {script_rel_path} mutated repository figures/ directory!"
    )

    assert proc.returncode == 0, (
        f"CLI failed (rc={proc.returncode}): {' '.join(cmd)}\n"
        f"--- STDOUT (tail) ---\n{proc.stdout[-2000:]}\n"
        f"--- STDERR (tail) ---\n{proc.stderr[-2000:]}"
    )
    return proc, out_dir, fig_dir


# ---------------------------------------------------------------------------
# Opaque-Box Contract Adapters (Models & Diagnostics)
# ---------------------------------------------------------------------------


def build_tiny_transformer(cfg: Any) -> Any:
    """Instantiate the contracted TinyTransformer model class from sdpa_dynamics.models."""
    import sdpa_dynamics.models as models_mod

    for cls_name in ("TinyTransformer", "TinyCausalTransformer"):
        cls = getattr(models_mod, cls_name, None)
        if cls is not None:
            return cls(cfg)
    raise ImportError(
        "sdpa_dynamics.models does not export TinyTransformer or TinyCausalTransformer; "
        f"available public names: {[n for n in dir(models_mod) if not n.startswith('_')]}"
    )


def unpack_forward_diagnostics(
    output: Any, n_layers: int
) -> tuple[Any, dict[str, list[Any]]]:
    """Normalize and validate model(input_ids, return_diagnostics=True) output.

    Supports both (lm_logits, diag_dict) tuple and single-dict return conventions
    while strictly validating presence and tensor ranks of attentions, attn_logits,
    values, and hidden_states.
    """
    if isinstance(output, tuple) and len(output) == 2:
        lm_logits, raw_diag = output
        assert getattr(lm_logits, "ndim", None) == 3, (
            f"Expected 3D lm_logits as 1st tuple item, got ndim={getattr(lm_logits, 'ndim', None)}"
        )
        assert isinstance(raw_diag, dict), (
            f"Expected diagnostics dict as 2nd tuple item, got {type(raw_diag).__name__}"
        )
    elif isinstance(output, dict):
        raw_diag = output
        lm_logits = None
        for key in ("lm_logits", "output_logits", "logits"):
            cand = raw_diag.get(key)
            if cand is not None and getattr(cand, "ndim", None) == 3:
                lm_logits = cand
                break
        assert lm_logits is not None, (
            f"Could not locate 3D lm_logits in dict output keys={list(raw_diag.keys())}"
        )
    else:
        raise AssertionError(
            f"Unexpected return type from forward(return_diagnostics=True): {type(output).__name__}"
        )

    attentions = raw_diag.get("attentions")
    assert attentions is not None and len(attentions) == n_layers, (
        f"Expected {n_layers} attention tensors, got {None if attentions is None else len(attentions)}"
    )

    attn_logits = raw_diag.get("attn_logits")
    if attn_logits is None:
        cand = raw_diag.get("logits")
        if isinstance(cand, (list, tuple)) or getattr(cand, "ndim", None) == 5:
            attn_logits = cand
    assert attn_logits is not None and len(attn_logits) == n_layers, (
        f"Expected {n_layers} attention logit tensors, got {None if attn_logits is None else len(attn_logits)}"
    )

    values = raw_diag.get("values")
    assert values is not None and len(values) == n_layers, (
        f"Expected {n_layers} value tensors, got {None if values is None else len(values)}"
    )

    hidden_states = raw_diag.get("hidden_states")
    assert hidden_states is not None and len(hidden_states) in (n_layers, n_layers + 1), (
        f"Expected {n_layers} or {n_layers + 1} hidden_states tensors, "
        f"got {None if hidden_states is None else len(hidden_states)}"
    )

    for idx in range(n_layers):
        assert attentions[idx].ndim == 4, f"attentions[{idx}] must be 4D (B, H, T, T)"
        assert attn_logits[idx].ndim == 4, f"attn_logits[{idx}] must be 4D (B, H, T, T)"
        assert values[idx].ndim == 4, f"values[{idx}] must be 4D (B, H, T, d_v)"
    for idx, hs in enumerate(hidden_states):
        assert hs.ndim == 3, f"hidden_states[{idx}] must be 3D (B, T, d_model)"

    normalized = {
        "attentions": list(attentions),
        "attn_logits": list(attn_logits),
        "values": list(values),
        "hidden_states": list(hidden_states),
    }
    return lm_logits, normalized
