"""Tier 4 E2E Tests: Pure-stdlib verification of committed research deliverables.

Uses ONLY Python stdlib + pytest (zero torch, numpy, or sdpa_dynamics imports).
Verifies:
- Suite 1/2/3 numerical JSON artifacts (results/{theory_sim,open_weights,controlled_train}/)
- Publication figures (figures/{theory_sim,open_weights,controlled_train}/)
- Documentation completeness (docs/literature_review.md, docs/research_directions.md,
  docs/experimental_report.md, README.md)
- Cross-artifact path consistency & zero stub placeholders
"""

from __future__ import annotations

import json
import math
import re
import struct
from pathlib import Path
from typing import Any

import pytest

SUITE_NAMES = ("theory_sim", "open_weights", "controlled_train")

_NONFINITE_STRINGS = frozenset(
    {"nan", "inf", "-inf", "+inf", "infinity", "-infinity", "+infinity"}
)
_WALL_CLOCK_RE = re.compile(
    r"(wall_clock|wall|elapsed|duration|runtime|seconds|time_sec)", re.IGNORECASE
)
_TIMESTAMP_RE = re.compile(
    r"(?:^|_)(timestamp|created_at|utc_time|date|datetime)(?:$|_)", re.IGNORECASE
)
_PROVENANCE_RE = re.compile(r"(config|args|seed|git|env|python|torch)", re.IGNORECASE)
_CITED_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9_./:-])(?:\.\./|\./)?"
    r"((?:results|figures|docs|experiments|src)/[A-Za-z0-9_./-]+\.(?:json|csv|png|pdf|md|py))"
)
_PLACEHOLDER_PATTERNS = (
    re.compile(r"\b(?:TODO|TBD|FIXME)\b"),
    re.compile(r"\blorem\s+ipsum\b", re.IGNORECASE),
    re.compile(r"\[insert\s+[^\]]+\]", re.IGNORECASE),
    re.compile(r"\bcoming\s+soon\b", re.IGNORECASE),
)


# ---------------------------------------------------------------------------
# Pure-Stdlib Strict Validation Helpers
# ---------------------------------------------------------------------------


def _reject_constant(token: str) -> Any:
    raise ValueError(f"Non-standard JSON constant {token!r}")


def _load_json_strict(path: Path) -> Any:
    text = path.read_text(encoding="utf-8")
    return json.loads(text, parse_constant=_reject_constant)


def _assert_no_nan_or_inf(obj: Any, path_ctx: str = "root") -> None:
    if obj is None or isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        assert math.isfinite(obj), f"Non-finite value at {path_ctx}: {obj!r}"
        return
    if isinstance(obj, str):
        assert obj.strip().lower() not in _NONFINITE_STRINGS, (
            f"Non-finite string token at {path_ctx}: {obj!r}"
        )
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            _assert_no_nan_or_inf(v, f"{path_ctx}[{k!r}]")
        return
    if isinstance(obj, list):
        for idx, item in enumerate(obj):
            _assert_no_nan_or_inf(item, f"{path_ctx}[{idx}]")


_DEFAULT_EXCLUDE_NUMERIC_KEYS = frozenset(
    {
        "metadata",
        "step",
        "layer",
        "seed",
        "epoch",
        "n_tokens",
        "dim",
        "n_layers",
        "n_heads",
        "d_model",
        "max_seq_len",
        "vocab_size",
        "batch_size",
        "seq_len",
        "index",
        "idx",
    }
)


def _collect_numeric_values(
    obj: Any,
    *,
    exclude_keys: frozenset[str] = _DEFAULT_EXCLUDE_NUMERIC_KEYS,
    floats_only: bool = False,
) -> list[float]:
    values: list[float] = []
    if isinstance(obj, bool) or obj is None:
        return values
    if isinstance(obj, float):
        if math.isfinite(obj):
            values.append(obj)
        return values
    if isinstance(obj, int):
        if not floats_only:
            values.append(float(obj))
        return values
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(k, str) and k in exclude_keys:
                continue
            values.extend(
                _collect_numeric_values(
                    v, exclude_keys=exclude_keys, floats_only=floats_only
                )
            )
        return values
    if isinstance(obj, list):
        for item in obj:
            values.extend(
                _collect_numeric_values(
                    item, exclude_keys=exclude_keys, floats_only=floats_only
                )
            )
    return values


def _iter_dict_items(d: Any):
    if isinstance(d, dict):
        for k, v in d.items():
            if isinstance(k, str):
                yield k, v
            if isinstance(v, dict):
                yield from _iter_dict_items(v)


def _extract_positive_wall_clock(summary: dict[str, Any]) -> float | None:
    meta = summary.get("metadata", {})
    for k, v in _iter_dict_items(meta):
        if (
            _WALL_CLOCK_RE.search(k)
            and isinstance(v, (int, float))
            and not isinstance(v, bool)
            and math.isfinite(v)
            and v > 0.0
        ):
            return float(v)
    return None


def _validate_png(path: Path) -> None:
    assert path.is_file(), f"Missing PNG file: {path}"
    size = path.stat().st_size
    assert size > 1024, f"PNG file too small ({size} bytes <= 1024): {path}"
    data = path.read_bytes()
    assert len(data) >= 24, f"Truncated PNG header: {path}"
    header = data[:24]
    assert header[:8] == b"\x89PNG\r\n\x1a\n", f"Invalid PNG magic bytes: {path}"
    assert header[8:12] == b"\x00\x00\x00\x0d", f"Invalid PNG IHDR chunk length: {path}"
    assert header[12:16] == b"IHDR", f"Missing PNG IHDR chunk: {path}"
    width, height = struct.unpack(">II", header[16:24])
    assert width >= 100 and height >= 100, (
        f"PNG dimensions too small ({width}x{height} < 100x100): {path}"
    )
    assert b"IEND" in data[-32:], f"Missing PNG IEND trailer: {path}"


def _validate_pdf(path: Path) -> None:
    assert path.is_file(), f"Missing PDF file: {path}"
    size = path.stat().st_size
    assert size > 1024, f"PDF file too small ({size} bytes <= 1024): {path}"
    data = path.read_bytes()
    assert data.startswith(b"%PDF-"), f"Invalid PDF header: {path}"
    assert b"%%EOF" in data[-2048:], f"Missing PDF %%EOF trailer: {path}"


def _extract_cited_paths(markdown_text: str) -> list[str]:
    matches = set()
    for match in _CITED_PATH_RE.finditer(markdown_text):
        rel = match.group(1)
        if any(ch in rel for ch in ("*", "<", ">", "{", "}", "..")):
            continue
        matches.add(rel)
    return sorted(matches)


def _find_placeholders(text: str) -> list[str]:
    hits: list[str] = []
    for pat in _PLACEHOLDER_PATTERNS:
        for m in pat.finditer(text):
            hits.append(m.group(0))
    return hits


def _collect_strings(obj: Any) -> list[str]:
    out: list[str] = []
    if isinstance(obj, str):
        out.append(obj)
    elif isinstance(obj, dict):
        for v in obj.values():
            out.extend(_collect_strings(v))
    elif isinstance(obj, list):
        for item in obj:
            out.extend(_collect_strings(item))
    return out


# ---------------------------------------------------------------------------
# Class 1: Suite Results Integrity (F9, F10, F11)
# ---------------------------------------------------------------------------


@pytest.mark.tier4
class TestSuiteResultsIntegrity:
    @pytest.mark.parametrize("suite_name", SUITE_NAMES)
    def test_summary_json_exists_and_valid_schema(
        self, project_root: Path, suite_name: str
    ) -> None:
        summary_path = project_root / "results" / suite_name / "summary.json"
        assert summary_path.is_file(), f"Missing suite summary: {summary_path}"
        assert summary_path.stat().st_size > 100, (
            f"Summary file too small ({summary_path.stat().st_size} bytes): {summary_path}"
        )

        summary = _load_json_strict(summary_path)
        assert isinstance(summary, dict), f"{summary_path} must be a JSON object"
        _assert_no_nan_or_inf(summary, str(summary_path))

        meta = summary.get("metadata")
        assert isinstance(meta, dict) and len(meta) > 0, (
            f"{summary_path} missing non-empty 'metadata' dict"
        )
        items = list(_iter_dict_items(meta))
        assert any(
            _TIMESTAMP_RE.search(k) and isinstance(v, str) and len(v.strip()) > 0
            for k, v in items
        ), f"{summary_path} metadata missing non-empty timestamp/date field"
        assert any(_PROVENANCE_RE.search(k) for k, _ in items), (
            f"{summary_path} metadata missing provenance (config/seed/git/env) field"
        )

        wall = _extract_positive_wall_clock(summary)
        assert wall is not None and wall > 0.0, (
            f"{summary_path} metadata missing finite positive wall-clock time"
        )

    @pytest.mark.parametrize("suite_name", SUITE_NAMES)
    def test_all_suite_jsons_zero_nan_inf(
        self, project_root: Path, suite_name: str
    ) -> None:
        suite_dir = project_root / "results" / suite_name
        assert suite_dir.is_dir(), f"Missing results directory: {suite_dir}"
        json_files = sorted(suite_dir.rglob("*.json"))
        assert len(json_files) >= 1, f"No JSON files found in {suite_dir}"
        for jf in json_files:
            data = _load_json_strict(jf)
            _assert_no_nan_or_inf(data, str(jf))

    @pytest.mark.parametrize("suite_name", SUITE_NAMES)
    def test_suite_results_nontrivial_numerical_content(
        self, project_root: Path, suite_name: str
    ) -> None:
        suite_dir = project_root / "results" / suite_name
        summary_path = suite_dir / "summary.json"
        assert summary_path.is_file(), f"Missing {summary_path}"
        summary = _load_json_strict(summary_path)

        json_files = sorted(suite_dir.rglob("*.json"))
        all_nums: list[float] = []
        float_nums: list[float] = []
        for jf in json_files:
            loaded = _load_json_strict(jf)
            all_nums.extend(_collect_numeric_values(loaded))
            float_nums.extend(_collect_numeric_values(loaded, floats_only=True))

        assert len(all_nums) >= 20, (
            f"{suite_name} has only {len(all_nums)} numeric measurements (expected >= 20)"
        )
        distinct = {round(v, 8) for v in all_nums}
        assert len(distinct) >= 5, (
            f"{suite_name} numeric results look constant/stubbed ({len(distinct)} distinct values)"
        )
        assert max(all_nums) > min(all_nums), (
            f"{suite_name} numeric results have zero spread (min == max == {min(all_nums)})"
        )
        assert len(float_nums) >= 10, (
            f"{suite_name} has only {len(float_nums)} float-typed measurements (expected >= 10)"
        )
        assert max(float_nums) > min(float_nums), (
            f"{suite_name} float-typed measured values have zero spread "
            f"(min == max == {min(float_nums)})"
        )

        non_meta_keys = [k for k in summary.keys() if k != "metadata"]
        has_multi_entry = len(non_meta_keys) >= 2 or len(json_files) >= 2 or any(
            isinstance(summary[k], (dict, list)) and len(summary[k]) >= 2
            for k in non_meta_keys
        )
        assert has_multi_entry, (
            f"{suite_name} does not contain multi-experiment/multi-condition results"
        )

    def test_theory_sim_domain_coverage(self, project_root: Path) -> None:
        suite_dir = project_root / "results" / "theory_sim"
        assert suite_dir.is_dir(), f"Missing {suite_dir}"
        blob = "\n".join(
            json.dumps(_load_json_strict(jf)).lower()
            for jf in sorted(suite_dir.rglob("*.json"))
        )
        assert "beta" in blob or "temperature" in blob
        assert "causal" in blob
        found_metrics = [
            tok for tok in ("cosine", "erank", "entropy", "sink", "ipr") if tok in blob
        ]
        assert len(found_metrics) >= 2, (
            f"Suite 1 results missing dynamical metric coverage; found={found_metrics}"
        )

    def test_open_weights_domain_coverage(self, project_root: Path) -> None:
        suite_dir = project_root / "results" / "open_weights"
        assert suite_dir.is_dir(), f"Missing {suite_dir}"
        blob = "\n".join(
            json.dumps(_load_json_strict(jf)).lower()
            for jf in sorted(suite_dir.rglob("*.json"))
        )
        families = {
            "pythia": ("pythia",),
            "marin": ("marin", "delphi"),
            "olmo": ("olmo",),
            "smollm": ("smollm",),
            "gpt2": ("gpt2", "gpt-2"),
        }
        present = [
            fam
            for fam, aliases in families.items()
            if any(alias in blob for alias in aliases)
        ]
        assert len(present) >= 3, (
            f"Suite 2 open_weights results must cover >= 3 model families; found={present}"
        )

    def test_controlled_train_domain_coverage(self, project_root: Path) -> None:
        suite_dir = project_root / "results" / "controlled_train"
        assert suite_dir.is_dir(), f"Missing {suite_dir}"
        blob = "\n".join(
            json.dumps(_load_json_strict(jf)).lower()
            for jf in sorted(suite_dir.rglob("*.json"))
        )
        opts_present = [
            opt for opt in ("adamw", "sgd", "muon", "adamh") if opt in blob
        ]
        assert len(opts_present) >= 3, (
            f"Suite 3 controlled_train must cover >= 3 optimizers; found={opts_present}"
        )
        signals = [
            tok
            for tok in ("loss", "sink", "cosine", "erank", "beta", "qk_norm")
            if tok in blob
        ]
        assert len(signals) >= 2, (
            f"Suite 3 controlled_train missing training/ablation metrics; found={signals}"
        )


# ---------------------------------------------------------------------------
# Class 2: Publication Figures Integrity (F9, F10, F11, F14)
# ---------------------------------------------------------------------------


@pytest.mark.tier4
class TestPublicationFiguresIntegrity:
    @pytest.mark.parametrize("suite_name", SUITE_NAMES)
    def test_suite_figure_directories_have_valid_plots(
        self, project_root: Path, suite_name: str
    ) -> None:
        fig_dir = project_root / "figures" / suite_name
        assert fig_dir.is_dir(), f"Missing figure directory: {fig_dir}"

        pngs = sorted(fig_dir.rglob("*.png"))
        pdfs = sorted(fig_dir.rglob("*.pdf"))
        assert len(pngs) + len(pdfs) >= 1, (
            f"Expected at least 1 PNG or PDF plot in {fig_dir}"
        )
        for p in pngs:
            _validate_png(p)
        for p in pdfs:
            _validate_pdf(p)

    def test_total_figure_count_and_no_empty_files(self, project_root: Path) -> None:
        fig_root = project_root / "figures"
        assert fig_root.is_dir(), f"Missing figures root directory: {fig_root}"

        zero_byte = [
            p for p in fig_root.rglob("*") if p.is_file() and p.stat().st_size == 0
        ]
        assert not zero_byte, f"Found 0-byte files under figures/: {zero_byte}"

        all_pngs = sorted(fig_root.rglob("*.png"))
        all_pdfs = sorted(fig_root.rglob("*.pdf"))
        for p in all_pngs:
            _validate_png(p)
        for p in all_pdfs:
            _validate_pdf(p)

        all_plots = all_pngs + all_pdfs
        assert len(all_plots) >= 6, (
            f"Expected at least 6 publication plots across figures/, found {len(all_plots)}"
        )


# ---------------------------------------------------------------------------
# Class 3: Documentation Completeness (F12, F13, F14)
# ---------------------------------------------------------------------------


@pytest.mark.tier4
class TestDocumentationCompleteness:
    def test_literature_review_substantive_and_complete(
        self, project_root: Path
    ) -> None:
        doc = project_root / "docs" / "literature_review.md"
        assert doc.is_file(), f"Missing {doc}"
        text = doc.read_text(encoding="utf-8")
        words = text.split()
        assert len(words) >= 1500, (
            f"literature_review.md too short ({len(words)} words < 1500)"
        )

        low = text.lower()
        assert re.search(r"attention\s+sink", low), "Missing attention sink coverage"
        assert "causal" in low, "Missing causal self-attention coverage"
        assert re.search(r"\bbeta\b|\\beta|temperature", low), "Missing SDPA temperature/beta coverage"
        assert "cluster" in low and re.search(r"particle|sphere|rank\s+collapse", low), (
            "Missing token clustering / particle dynamics coverage"
        )
        assert "residual" in low, "Missing residual clustering coverage"
        assert "optimizer" in low, "Missing optimizer discussion"
        opts_cited = [o for o in ("adamw", "muon", "adamh", "sgd") if o in low]
        assert len(opts_cited) >= 2, f"Expected >= 2 optimizers discussed; found={opts_cited}"
        assert "marin" in low and "olmo" in low, "Missing Marin and OLMo open-weight coverage"

        citations = re.findall(r"(?:199\d|20[012]\d|arxiv:\s*\d{4}\.\d{4,5})", low)
        assert len(set(citations)) >= 10 or len(citations) >= 15, (
            "Insufficient academic citations/years in literature_review.md"
        )
        assert re.search(r"^#{1,3}\s+.*(?:references|bibliography)", text, re.IGNORECASE | re.MULTILINE), (
            "Missing References/Bibliography section in literature_review.md"
        )

    def test_research_directions_substantive_and_falsifiable(
        self, project_root: Path
    ) -> None:
        doc = project_root / "docs" / "research_directions.md"
        assert doc.is_file(), f"Missing {doc}"
        text = doc.read_text(encoding="utf-8")
        words = text.split()
        assert len(words) >= 600, (
            f"research_directions.md too short ({len(words)} words < 600)"
        )
        low = text.lower()
        assert re.search(r"limitation|gap|mismatch|assumption", low), (
            "Missing theory-vs-empirical limitations analysis"
        )
        headings = re.findall(r"^#{2,4}\s+.+", text, re.MULTILINE)
        assert len(headings) >= 4, (
            f"Expected >= 4 section/direction headings in research_directions.md, found {len(headings)}"
        )
        assert re.search(r"falsif|hypothesis|predict|testable|experiment", low), (
            "Missing falsifiable hypothesis / experimental framing"
        )

    def test_experimental_report_synthesizes_results_and_artifacts(
        self, project_root: Path
    ) -> None:
        doc = project_root / "docs" / "experimental_report.md"
        assert doc.is_file(), f"Missing {doc}"
        text = doc.read_text(encoding="utf-8")
        words = text.split()
        assert len(words) >= 1000, (
            f"experimental_report.md too short ({len(words)} words < 1000)"
        )
        low = text.lower()
        assert re.search(r"theory_sim|suite\s*1|dynamical", low), "Missing Suite 1 synthesis"
        assert re.search(r"open_weights|suite\s*2|olmo|marin|pythia", low), "Missing Suite 2 synthesis"
        assert re.search(r"controlled_train|suite\s*3|optimizer", low), "Missing Suite 3 synthesis"
        assert re.search(
            r"negative\s+result|falsif|not\s+confirm|contradict|diverg|null\s+result", low
        ), "Missing explicit discussion of negative/falsified results"

        cited = _extract_cited_paths(text)
        assert any(p.startswith("results/") and p.endswith(".json") for p in cited), (
            "experimental_report.md must cite at least one results/.../*.json file"
        )
        assert any(
            p.startswith("figures/") and p.endswith((".png", ".pdf")) for p in cited
        ), "experimental_report.md must cite at least one figures/.../*.(png|pdf) file"

    def test_readme_overview_findings_and_reproduction(
        self, project_root: Path
    ) -> None:
        readme = project_root / "README.md"
        assert readme.is_file(), f"Missing {readme}"
        text = readme.read_text(encoding="utf-8")
        words = text.split()
        assert len(words) >= 300, f"README.md too short ({len(words)} words < 300)"

        assert "uv run" in text, "README.md missing 'uv run' reproduction commands"
        for cli in ("run_theory_sim.py", "run_open_weights.py", "run_controlled_train.py"):
            assert cli in text, f"README.md missing CLI reference: {cli}"
        assert "pytest" in text, "README.md missing pytest verification command"
        assert re.search(r"finding|result|summary", text, re.IGNORECASE), (
            "README.md missing key findings / results overview"
        )


# ---------------------------------------------------------------------------
# Class 4: Cross-Artifact Consistency & Hygiene (F14, F15)
# ---------------------------------------------------------------------------


@pytest.mark.tier4
class TestCrossArtifactConsistency:
    def test_all_cited_artifact_paths_exist(self, project_root: Path) -> None:
        sources = [
            project_root / "docs" / "experimental_report.md",
            project_root / "README.md",
        ]
        all_cited: set[str] = set()
        for src in sources:
            assert src.is_file(), f"Missing documentation file: {src}"
            all_cited.update(_extract_cited_paths(src.read_text(encoding="utf-8")))

        assert any(p.startswith("results/") and p.endswith(".json") for p in all_cited), (
            "No concrete results/.../*.json path cited in experimental_report.md or README.md"
        )
        assert any(
            p.startswith("figures/") and p.endswith((".png", ".pdf")) for p in all_cited
        ), "No concrete figures/.../*.(png|pdf) path cited in experimental_report.md or README.md"

        missing = [rel for rel in sorted(all_cited) if not (project_root / rel).exists()]
        assert not missing, f"Cited artifact paths do not exist on disk: {missing}"

    def test_no_placeholder_tokens_in_docs_or_results(
        self, project_root: Path
    ) -> None:
        doc_paths = [
            project_root / "docs" / "literature_review.md",
            project_root / "docs" / "research_directions.md",
            project_root / "docs" / "experimental_report.md",
            project_root / "README.md",
        ]
        for dp in doc_paths:
            assert dp.is_file(), f"Missing doc file: {dp}"
            hits = _find_placeholders(dp.read_text(encoding="utf-8"))
            assert not hits, f"Found placeholder tokens in {dp}: {hits}"

        for suite_name in SUITE_NAMES:
            suite_dir = project_root / "results" / suite_name
            sp = suite_dir / "summary.json"
            assert sp.is_file(), f"Missing summary.json: {sp}"
            json_files = sorted(suite_dir.rglob("*.json"))
            assert len(json_files) >= 1, f"No JSON files found in {suite_dir}"
            for jf in json_files:
                strings = _collect_strings(_load_json_strict(jf))
                hits = [h for s in strings for h in _find_placeholders(s)]
                assert not hits, f"Found placeholder tokens in {jf}: {hits}"
