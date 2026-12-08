"""Ground Rule 6 Citation Verifier: fetch and record exact arXiv titles for every cited arXiv ID."""

from __future__ import annotations

import argparse
import json
import re
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ARXIV_ID_RE = re.compile(r"arXiv:(\d{4}\.\d{4,5})(?:v\d+)?", re.IGNORECASE)
ATOM_NS = {"atom": "http://www.w3.org/2005/Atom"}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Verify arXiv IDs cited in markdown reports against the arXiv API."
    )
    parser.add_argument("markdown_files", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, default=Path("docs/references_verified.json"))
    parser.add_argument("--timeout", type=int, default=20)
    return parser.parse_args(argv)


def extract_arxiv_ids(text: str) -> list[str]:
    return sorted(set(ARXIV_ID_RE.findall(text)))


def fetch_arxiv_metadata(arxiv_ids: list[str], timeout: int = 20) -> dict[str, dict[str, Any]]:
    """Query export.arxiv.org/api/query for a batch of arXiv IDs."""
    if not arxiv_ids:
        return {}
    url = f"https://export.arxiv.org/api/query?id_list={','.join(arxiv_ids)}&max_results={len(arxiv_ids)}"
    req = urllib.request.Request(url, headers={"User-Agent": "sdpa-dynamics-citation-audit/0.2"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        xml_bytes = resp.read()
    root = ET.fromstring(xml_bytes)
    fetched_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    out: dict[str, dict[str, Any]] = {}
    for entry in root.findall("atom:entry", ATOM_NS):
        id_el = entry.find("atom:id", ATOM_NS)
        title_el = entry.find("atom:title", ATOM_NS)
        pub_el = entry.find("atom:published", ATOM_NS)
        if id_el is None or title_el is None or not id_el.text or not title_el.text:
            continue
        m = re.search(r"(\d{4}\.\d{4,5})", id_el.text)
        if not m:
            continue
        aid = m.group(1)
        clean_title = " ".join(title_el.text.split())
        authors = [
            " ".join(a.text.split())
            for a in entry.findall("atom:author/atom:name", ATOM_NS)
            if a.text
        ]
        out[aid] = {
            "arxiv_id": aid,
            "title": clean_title,
            "authors": authors,
            "published": pub_el.text.strip() if (pub_el is not None and pub_el.text) else "",
            "fetched_at": fetched_at,
        }
    return out


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    all_ids: set[str] = set()
    for path in args.markdown_files:
        all_ids.update(extract_arxiv_ids(path.read_text(encoding="utf-8")))
    sorted_ids = sorted(all_ids)
    meta = fetch_arxiv_metadata(sorted_ids, timeout=args.timeout)
    missing = [aid for aid in sorted_ids if aid not in meta]

    payload = {
        "sources": [str(p) for p in args.markdown_files],
        "n_cited": len(sorted_ids),
        "n_verified": len(meta),
        "missing": missing,
        "references": meta,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[Citations] Verified {len(meta)}/{len(sorted_ids)} arXiv IDs -> {args.output}")
    if missing:
        print(f"[Citations] Missing/unverified: {missing}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
