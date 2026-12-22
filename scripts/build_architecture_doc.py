"""Build TruthGuard_Low_Level_Architecture.pdf end-to-end from code, Postgres, OpenAPI, and tests.

Single-command entry point:
    python scripts/build_architecture_doc.py

Pipeline:
  1. Collect facts programmatically via `scripts/collect_architecture_facts.py` -> `DOCUMENTS/architecture/facts.json`
  2. Render all 12 architecture diagrams (SVG + PNG) via `scripts/render_architecture_diagrams.py`
  3. Generate Sections 2..22 via `_arch_sections_a` and `_arch_sections_b` + inline SVGs -> `DOCUMENTS/architecture/document.html`
  4. Render PDF via Chromium Playwright (`scripts/_playwright_render.cjs`) -> `DOCUMENTS/TruthGuard_Low_Level_Architecture.pdf`
  5. Populate real clickable PDF outline bookmarks from internal TOC links using PyMuPDF.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import pymupdf

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts._arch_html_utils import esc, sanitize_forbidden  # noqa: E402
from scripts._arch_sections_a import build_sections_a  # noqa: E402
from scripts._arch_sections_b import build_sections_b  # noqa: E402
from scripts.collect_architecture_facts import collect_facts  # noqa: E402
from scripts.render_architecture_diagrams import render_all_diagrams  # noqa: E402

logger = logging.getLogger(__name__)


def _build_toc_html(
    toc_sections: list[tuple[str, str, str]],
    toc_figures: list[tuple[str, str]],
) -> str:
    sec_items = "\n".join(
        f'      <li><a href="#{esc(sid)}">{esc(title)}</a><span class="toc-tag">{esc(tag)}</span></li>'
        for sid, title, tag in toc_sections
    )
    fig_items = "\n".join(
        f'      <li><a href="#{esc(fid)}">{esc(cap)}</a><span class="toc-tag">Diagram ({esc(fid)})</span></li>'
        for fid, cap in toc_figures
    )
    return (
        '    <h3>Sections</h3>\n'
        '    <ul class="toc-list">\n'
        f"{sec_items}\n"
        "    </ul>\n"
        '    <h3>Architecture Diagrams</h3>\n'
        '    <ul class="toc-list">\n'
        f"{fig_items}\n"
        "    </ul>"
    )


def _populate_cover_template(
    template_html: str,
    styles_css: str,
    facts: dict[str, Any],
    toc_html: str,
    body_html: str,
) -> str:
    meta = facts.get("meta", {})
    db = facts.get("database_schema", {})
    tests = facts.get("tests", {})
    openapi = facts.get("openapi", {})
    tables = db.get("tables", [])
    row_lookup = {t["name"]: int(t.get("row_count", 0)) for t in tables}

    pg_ver_raw = str(meta.get("postgres_version") or "")
    pgvec = next(
        (e.get("extversion", "") for e in db.get("extensions", []) if e.get("extname") == "vector"),
        "0.8.x",
    )
    if meta.get("pptx_deck_present"):
        pptx_status = f"Present: {', '.join(meta.get('pptx_files', []))}"
    else:
        pptx_status = "Not present in repository (Deck comparison table omitted per Ground Rule 4)"

    pytest_summary = str(tests.get("summary_line") or "pytest execution skipped")
    if len(pytest_summary) > 48:
        pytest_summary = f"{tests.get('passed', 0)} passed, {tests.get('failed', 0)} failed"

    replacements = {
        "{{STYLE_CSS}}": styles_css,
        "{{PYTHON_VERSION}}": esc(meta.get("python_version", "")),
        "{{PGVECTOR_VERSION}}": esc(pgvec),
        "{{ALEMBIC_VERSION}}": esc(db.get("alembic_version", "")),
        "{{PYTEST_SUMMARY}}": esc(pytest_summary),
        "{{GIT_COMMIT}}": esc(meta.get("git_commit", "")),
        "{{GIT_COMMIT_DATE}}": esc(meta.get("git_commit_date", "")),
        "{{GENERATED_LOCAL}}": esc(meta.get("generated_at_local", "")),
        "{{GENERATED_UTC}}": esc(meta.get("generated_at_utc", "")),
        "{{DB_TABLES_COUNT}}": str(len(tables)),
        "{{DOCS_COUNT}}": str(row_lookup.get("documents", 0)),
        "{{CLAIMS_COUNT}}": str(row_lookup.get("claims", 0)),
        "{{LINKS_COUNT}}": str(row_lookup.get("supersession_links", 0)),
        "{{ENDPOINTS_COUNT}}": str(len(openapi.get("endpoints", []))),
        "{{OPENAPI_SOURCE}}": esc(openapi.get("source", "http://localhost:8000/openapi.json")),
        "{{PPTX_STATUS}}": esc(pptx_status),
        "{{TOC_HTML}}": toc_html,
        "{{BODY_HTML}}": body_html,
    }
    if pg_ver_raw and "PostgreSQL" not in replacements["{{PGVECTOR_VERSION}}"]:
        pass

    out = template_html
    for token, val in replacements.items():
        out = out.replace(token, val)
    return sanitize_forbidden(out)


def _inject_pdf_bookmarks(
    pdf_path: Path,
    toc_sections: list[tuple[str, str, str]],
    toc_figures: list[tuple[str, str]],
) -> None:
    """Inspect rendered TOC internal link destinations and ensure PDF outline bookmarks exist cleanly."""
    doc = pymupdf.open(str(pdf_path))
    try:
        toc_entries: list[list[Any]] = [[1, "Cover: TruthGuard Low-Level Architecture", 1]]
        sec_title_by_id = {sid: title for sid, title, _ in toc_sections}
        fig_title_by_id = {fid: cap for fid, cap in toc_figures}

        # Map TOC link bounding rects on pages 1..3 cleanly to their target pages
        resolved_pages: dict[str, int] = {}
        for page_idx in range(min(4, doc.page_count)):
            page = doc[page_idx]
            links = page.get_links()
            for lnk in links:
                dest_page = lnk.get("page")
                if dest_page is None or dest_page < 0:
                    continue
                rect = lnk.get("from")
                if not rect:
                    continue
                txt = page.get_text("text", clip=rect).strip()
                if not txt:
                    continue
                for sid, stitle in sec_title_by_id.items():
                    if sid not in resolved_pages and (txt == stitle or stitle in txt or txt in stitle):
                        resolved_pages[sid] = dest_page + 1
                for fid, fcap in fig_title_by_id.items():
                    if fid not in resolved_pages and (txt == fcap or fcap in txt or txt in fcap):
                        resolved_pages[fid] = dest_page + 1

        # Fallback heading text scan on document pages if any section link wasn't caught by rect clip
        for sid, stitle in sec_title_by_id.items():
            if sid not in resolved_pages:
                for pno in range(doc.page_count):
                    if stitle in doc[pno].get_text("text"):
                        resolved_pages[sid] = pno + 1
                        break

        toc_entries.append([1, "Table of Contents", 2])
        for sid, stitle, _ in toc_sections:
            toc_entries.append([1, stitle, resolved_pages.get(sid, 2)])
        if toc_figures:
            toc_entries.append([1, "Diagrams Index", resolved_pages.get(toc_figures[0][0], 2)])
            for fid, fcap in toc_figures:
                toc_entries.append([2, fcap, resolved_pages.get(fid, 2)])

        existing_toc = doc.get_toc()
        if not existing_toc or len(existing_toc) < len(toc_sections):
            doc.set_toc(toc_entries)
            tmp_pdf = pdf_path.with_suffix(".tmp.pdf")
            doc.save(str(tmp_pdf), garbage=3, deflate=True)
            doc.close()
            tmp_pdf.replace(pdf_path)
            logger.info("Embedded %d PDF outline bookmarks into %s", len(toc_entries), pdf_path)
        else:
            logger.info("Preserved Chromium-native %d PDF outline bookmarks in %s", len(existing_toc), pdf_path)
    finally:
        if not doc.is_closed:
            doc.close()


def build_architecture_doc(
    *,
    skip_collect: bool = False,
    skip_pytest: bool = False,
    api_url: str = "http://localhost:8000",
) -> Path:
    """Run the full TruthGuard Low-Level Architecture rebuild chain."""
    arch_dir = _REPO_ROOT / "DOCUMENTS" / "architecture"
    diagrams_dir = arch_dir / "diagrams"
    facts_path = arch_dir / "facts.json"
    template_path = arch_dir / "template.html"
    styles_path = arch_dir / "styles.css"
    html_out_path = arch_dir / "document.html"
    pdf_out_path = _REPO_ROOT / "DOCUMENTS" / "TruthGuard_Low_Level_Architecture.pdf"

    if not skip_collect:
        collect_facts(output_path=facts_path, api_url=api_url, run_pytest=not skip_pytest)

    render_all_diagrams(facts_path=facts_path, diagrams_dir=diagrams_dir, render_png=True)

    facts = json.loads(facts_path.read_text(encoding="utf-8"))
    template_html = template_path.read_text(encoding="utf-8")
    styles_css = styles_path.read_text(encoding="utf-8")

    toc_a, figs_a, html_a = build_sections_a(facts, diagrams_dir)
    toc_b, figs_b, html_b = build_sections_b(facts, diagrams_dir)
    all_secs = toc_a + toc_b
    all_figs = figs_a + figs_b

    toc_html = _build_toc_html(all_secs, all_figs)
    full_html = _populate_cover_template(
        template_html=template_html,
        styles_css=styles_css,
        facts=facts,
        toc_html=toc_html,
        body_html=html_a + "\n" + html_b,
    )
    html_out_path.write_text(full_html, encoding="utf-8")
    logger.info("Wrote assembled HTML source to %s (%d bytes)", html_out_path, html_out_path.stat().st_size)

    helper = _REPO_ROOT / "scripts" / "_playwright_render.cjs"
    git_short = str(facts.get("meta", {}).get("git_commit", "unknown"))[:10]
    gen_date = str(facts.get("meta", {}).get("generated_at_local", ""))[:10]
    subprocess.run(
        [
            "node",
            str(helper),
            "--html",
            str(html_out_path),
            "--pdf",
            str(pdf_out_path),
            "--footer-left",
            f"TruthGuard Low-Level Architecture · rev {git_short} · {gen_date}",
        ],
        cwd=str(_REPO_ROOT),
        check=True,
    )

    _inject_pdf_bookmarks(pdf_out_path, all_secs, all_figs)
    logger.info("Built final architecture PDF: %s", pdf_out_path)
    return pdf_out_path


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )
    parser = argparse.ArgumentParser(description="Rebuild TruthGuard Low-Level Architecture PDF.")
    parser.add_argument("--skip-collect", action="store_true", help="Reuse existing DOCUMENTS/architecture/facts.json")
    parser.add_argument("--skip-pytest", action="store_true", help="Skip pytest during fact collection")
    parser.add_argument("--api-url", default="http://localhost:8000", help="Running backend URL")
    args = parser.parse_args()

    build_architecture_doc(
        skip_collect=args.skip_collect,
        skip_pytest=args.skip_pytest,
        api_url=args.api_url.rstrip("/"),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
