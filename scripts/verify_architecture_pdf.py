"""Programmatic QA & page rasterization checks for TruthGuard_Low_Level_Architecture.pdf."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path
from typing import Any

import pymupdf

_REPO_ROOT = Path(__file__).resolve().parent.parent
_FORBIDDEN_RE = re.compile(r"\b(?:TODO|lorem|TBD|placeholder)\b", re.IGNORECASE)


def verify_and_render_pdf(
    pdf_path: Path,
    facts_path: Path,
    pages_out_dir: Path,
    dpi: int = 140,
) -> dict[str, Any]:
    facts = json.loads(facts_path.read_text(encoding="utf-8"))
    doc = pymupdf.open(str(pdf_path))
    try:
        page_texts = [doc[i].get_text("text") for i in range(doc.page_count)]
        full_text = "\n".join(page_texts)

        # 1. TOC links on initial pages (cover + TOC pages): Chromium uses LINK_NAMED (#id) or LINK_GOTO
        named_dests = doc.resolve_names()
        internal_links: list[dict[str, Any]] = []
        broken_links: list[dict[str, Any]] = []
        for p_idx in range(min(5, doc.page_count)):
            for lnk in doc[p_idx].get_links():
                kind = lnk.get("kind")
                if kind == pymupdf.LINK_GOTO:
                    target_p = lnk.get("page", -1)
                    internal_links.append({"from_page": p_idx + 1, "kind": "GOTO", "to_page": target_p + 1})
                    if target_p < 0 or target_p >= doc.page_count:
                        broken_links.append({"from_page": p_idx + 1, "link": str(lnk)})
                elif kind == pymupdf.LINK_NAMED:
                    dest = lnk.get("nameddest", "")
                    resolved = named_dests.get(dest)
                    if not resolved or resolved.get("page", -1) < 0 or resolved.get("page", -1) >= doc.page_count:
                        broken_links.append({"from_page": p_idx + 1, "nameddest": dest})
                    else:
                        internal_links.append({"from_page": p_idx + 1, "kind": "NAMED", "dest": dest, "to_page": resolved["page"] + 1})

        # 2. PDF bookmarks
        bookmarks = doc.get_toc()

        # 3. Forbidden words check (TODO, lorem, TBD, placeholder)
        forbidden_hits: list[dict[str, Any]] = []
        for p_idx, ptxt in enumerate(page_texts, start=1):
            for m in _FORBIDDEN_RE.finditer(ptxt):
                snippet = ptxt[max(0, m.start() - 30) : min(len(ptxt), m.end() + 30)].replace("\n", " ")
                forbidden_hits.append({"page": p_idx, "word": m.group(0), "snippet": snippet})

        # 4. Diagrams presence check
        expected_diagrams = [
            "1. System Context Diagram",
            "2. End-to-End TruthGuard Architecture Pipeline",
            "3. Module Dependency Graph",
            "4. Database Entity-Relationship Diagram",
            "5. Ingestion Sequence Diagram",
            "6. Hybrid Retrieval & Filtering Sequence Diagram",
            "7. Step 3 Synthesizer Execution",
            "8. Step 4 Red-Team Critic Checks",
            "9. Step 5 Resolver: Deterministic Authority Calculus",
            "10. Shared LLM Provider, Resilience",
            "11. Frontend React SPA Routes",
            "12. POST /ask Request Lifecycle",
        ]
        missing_diagrams = [d for d in expected_diagrams if d not in full_text]

        # 5. OpenAPI endpoints presence check inside Section 15 body (collapse whitespace in case path wraps)
        api_paths = sorted({ep["path"] for ep in facts.get("openapi", {}).get("endpoints", [])})
        sec15_idx = full_text.rfind("15. API Reference")
        sec16_idx = full_text.rfind("16. Frontend Architecture")
        sec15_raw = full_text[sec15_idx:sec16_idx] if (sec15_idx != -1 and sec16_idx > sec15_idx) else full_text
        sec15_compact = re.sub(r"\s+", "", sec15_raw)
        missing_endpoints = [p for p in api_paths if p not in sec15_raw and p not in sec15_compact]

        # 6. Database tables presence check inside Section 6 body (search after TOC via rfind)
        db_tables = [t["name"] for t in facts.get("database_schema", {}).get("tables", [])]
        sec06_idx = full_text.rfind("6. Data Model")
        sec07_idx = full_text.rfind("7. Ingestion Pipeline")
        sec06_text = full_text[sec06_idx:sec07_idx] if (sec06_idx != -1 and sec07_idx > sec06_idx) else full_text
        missing_tables = [t for t in db_tables if t not in sec06_text]

        # 7. Check for near-empty blank pages (text length < 40 chars and 0 drawings)
        suspected_blank_pages: list[int] = []
        for p_idx in range(doc.page_count):
            p = doc[p_idx]
            txt = p.get_text("text").strip()
            drawings = len(p.get_drawings())
            # Strip repeating header/footer boilerplate approximation
            if len(txt) < 120 and drawings < 5:
                suspected_blank_pages.append(p_idx + 1)

        # 8. Render every single page to PNG
        if pages_out_dir.exists():
            shutil.rmtree(pages_out_dir)
        pages_out_dir.mkdir(parents=True, exist_ok=True)
        rendered_pages: list[str] = []
        for p_idx in range(doc.page_count):
            pix = doc[p_idx].get_pixmap(dpi=dpi)
            out_png = pages_out_dir / f"page_{p_idx + 1:02d}.png"
            pix.save(str(out_png))
            rendered_pages.append(str(out_png))

        report = {
            "pdf_path": str(pdf_path),
            "page_count": doc.page_count,
            "toc_bookmarks_count": len(bookmarks),
            "internal_links_count": len(internal_links),
            "broken_internal_links": broken_links,
            "forbidden_words_hits": forbidden_hits,
            "missing_diagrams": missing_diagrams,
            "missing_api_endpoints_in_sec15": missing_endpoints,
            "missing_db_tables_in_sec06": missing_tables,
            "suspected_blank_pages": suspected_blank_pages,
            "rendered_pages_dir": str(pages_out_dir),
            "rendered_pages_count": len(rendered_pages),
        }
        return report
    finally:
        doc.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="Programmatically verify architecture PDF and render pages to PNG.")
    parser.add_argument(
        "--pdf",
        default=str(_REPO_ROOT / "DOCUMENTS" / "TruthGuard_Low_Level_Architecture.pdf"),
    )
    parser.add_argument(
        "--facts",
        default=str(_REPO_ROOT / "DOCUMENTS" / "architecture" / "facts.json"),
    )
    parser.add_argument(
        "--pages-dir",
        required=True,
    )
    parser.add_argument("--dpi", type=int, default=130)
    args = parser.parse_args()

    rep = verify_and_render_pdf(
        pdf_path=Path(args.pdf),
        facts_path=Path(args.facts),
        pages_out_dir=Path(args.pages_dir),
        dpi=args.dpi,
    )
    sys.stdout.write(json.dumps(rep, indent=2) + "\n")
    ok = (
        len(rep["broken_internal_links"]) == 0
        and len(rep["forbidden_words_hits"]) == 0
        and len(rep["missing_diagrams"]) == 0
        and len(rep["missing_api_endpoints_in_sec15"]) == 0
        and len(rep["missing_db_tables_in_sec06"]) == 0
        and rep["toc_bookmarks_count"] >= 20
        and rep["internal_links_count"] >= 20
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
