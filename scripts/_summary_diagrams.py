"""Programmatic SVG diagram generators and 300 DPI PNG renderer for TruthGuard summary docs.

Generates:
  1. `build_block_diagram_svg(facts)` — Full-page A4 landscape system architecture block diagram
     (`viewBox="0 0 1047 648"`, all text >= 14.8px so rendered physical size is >= 11 pt).
  2. `build_erd_summary_svg(facts)` — Compact Page 2 ERD (`viewBox="0 0 490 455"`, all text >= 14.8px)
     covering all 8 live PostgreSQL tables, key constraints/indexes, and FK links.
  3. `write_and_render_block_diagram(facts, out_dir)` — Writes `block_diagram.svg`, renders
     `block_diagram.png` via Chromium Playwright at `deviceScaleFactor=3.125`, and writes a
     300 DPI `pHYs` chunk (11811 px/m) cleanly using stdlib `struct` + `zlib`.
"""

from __future__ import annotations

import argparse
import json
import struct
import subprocess
import zlib
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

_REPO_ROOT = Path(__file__).resolve().parent.parent

# Consistent palette matching render_architecture_diagrams.py
PALETTE = {
    "code": {
        "fill": "#ecfeff",
        "header": "#0f766e",
        "stroke": "#0f766e",
        "text": "#0f172a",
        "cite": "#115e59",
    },
    "db": {
        "fill": "#f5f3ff",
        "header": "#6d28d9",
        "stroke": "#6d28d9",
        "text": "#1e1b4b",
        "cite": "#5b21b6",
    },
    "model": {
        "fill": "#f8fafc",
        "header": "#334155",
        "stroke": "#475569",
        "text": "#0f172a",
        "cite": "#334155",
    },
    "planned": {
        "fill": "#fafafa",
        "header": "#64748b",
        "stroke": "#64748b",
        "text": "#334155",
        "cite": "#475569",
    },
}

ARROW_COLORS = {
    "code": "#0f766e",
    "db": "#6d28d9",
    "model": "#475569",
    "dashed": "#64748b",
    "loop": "#b45309",
}


def _block(
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    lines: list[tuple[str, str]],
    *,
    kind: str = "code",
    dashed: bool = False,
    first_y_offset: float = 36.0,
    line_step: float = 16.0,
) -> str:
    """Render a crisp rounded card with top accent bar, title, monospace citations, and action verbs.

    Each tuple in `lines` is `(style_kind, text)` where `style_kind` is `"mono"` or `"sans"`.
    All text is strictly >= 14.8px.
    """
    p = PALETTE[kind]
    dash = ' stroke-dasharray="6,4"' if (dashed or kind == "planned") else ""
    parts = [
        "<g>",
        f'  <rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="7" fill="{p["fill"]}" stroke="{p["stroke"]}" stroke-width="1.7"{dash}/>',
        f'  <path d="M {x:.1f} {y + 21:.1f} L {x:.1f} {y + 7:.1f} Q {x:.1f} {y:.1f} {x + 7:.1f} {y:.1f} L {x + w - 7:.1f} {y:.1f} Q {x + w:.1f} {y:.1f} {x + w:.1f} {y + 7:.1f} L {x + w:.1f} {y + 21:.1f} Z" fill="{p["header"]}"/>',
        f'  <text x="{x + 9:.1f}" y="{y + 16.5:.1f}" class="tg-box-title" fill="#ffffff">{escape(title)}</text>',
    ]
    ly = y + first_y_offset
    for style_kind, text in lines:
        if style_kind == "mono":
            parts.append(
                f'  <text x="{x + 9:.1f}" y="{ly:.1f}" class="tg-mono" fill="{p["cite"]}">{escape(text)}</text>'
            )
        else:
            parts.append(
                f'  <text x="{x + 9:.1f}" y="{ly:.1f}" class="tg-body" fill="{p["text"]}">{escape(text)}</text>'
            )
        ly += line_step
    parts.append("</g>")
    return "\n".join(parts)


def _arrow_path(
    d: str,
    label: str,
    lx: float,
    ly: float,
    *,
    kind: str = "code",
    dashed: bool = False,
    label_w: float | None = None,
    anchor: str = "middle",
) -> str:
    """Render an orthogonal/curved arrow with a crisp opaque-white-backed >=14.8px label."""
    color = ARROW_COLORS.get(kind, "#0f766e")
    marker = f"arrow-{kind}"
    dash_attr = ' stroke-dasharray="5,4"' if dashed else ""
    out = [
        f'<path d="{d}" fill="none" stroke="{color}" stroke-width="1.8"{dash_attr} marker-end="url(#{marker})"/>'
    ]
    if label:
        est_w = label_w if label_w is not None else max(38.0, len(label) * 7.2 + 12.0)
        if anchor == "start":
            rx = lx - 4.0
        elif anchor == "end":
            rx = lx - est_w + 4.0
        else:
            rx = lx - est_w / 2.0
        ry = ly - 13.5
        out.append(
            f'<rect x="{rx:.1f}" y="{ry:.1f}" width="{est_w:.1f}" height="18.0" rx="3" fill="#ffffff" fill-opacity="0.95"/>'
        )
        out.append(
            f'<text x="{lx:.1f}" y="{ly:.1f}" text-anchor="{anchor}" class="tg-edge-label" fill="{color}">{escape(label)}</text>'
        )
    return "\n".join(out)


def build_block_diagram_svg(facts: dict[str, Any]) -> str:
    """Build the full-page A4 landscape TruthGuard system block diagram (`1047 x 648`)."""
    W, H = 1047, 648
    meta = facts.get("meta", {})
    git_hash = str(meta.get("git_commit", ""))[:10] or "unknown"
    commit_date = str(meta.get("git_commit_date", ""))[:10] or "unknown"
    build_date = (
        str(meta.get("generated_at_local") or meta.get("generated_at_utc") or "")[:10]
        or "unknown"
    )

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="TruthGuard System Architecture Block Diagram">',
        "<defs>",
        "  <style>",
        '    .tg-title { font-family: "Segoe UI", Arial, sans-serif; font-size: 18px; font-weight: 700; fill: #0f172a; }',
        '    .tg-subtitle { font-family: "Segoe UI", Arial, sans-serif; font-size: 14.8px; font-weight: 600; fill: #475569; }',
        '    .tg-lane-hdr { font-family: "Segoe UI", Arial, sans-serif; font-size: 15px; font-weight: 700; }',
        '    .tg-box-title { font-family: "Segoe UI", Arial, sans-serif; font-size: 15px; font-weight: 700; }',
        '    .tg-body { font-family: "Segoe UI", Arial, sans-serif; font-size: 14.8px; font-weight: 400; }',
        '    .tg-mono { font-family: "Consolas", "Courier New", monospace; font-size: 14.8px; font-weight: 400; }',
        '    .tg-subbox { font-family: "Segoe UI", Arial, sans-serif; font-size: 14.8px; font-weight: 700; fill: #0f766e; }',
        '    .tg-edge-label { font-family: "Segoe UI", Arial, sans-serif; font-size: 14.8px; font-weight: 700; }',
        '    .tg-legend { font-family: "Segoe UI", Arial, sans-serif; font-size: 14.8px; font-weight: 600; fill: #334155; }',
        '    .tg-footer { font-family: "Consolas", "Courier New", monospace; font-size: 14.8px; fill: #475569; }',
        "  </style>",
    ]
    for kind, color in ARROW_COLORS.items():
        parts.append(
            f'  <marker id="arrow-{kind}" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">'
            f'<path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="{color}"/></marker>'
        )
    parts.append("</defs>")
    parts.append(f'<rect x="0" y="0" width="{W}" height="{H}" fill="#ffffff"/>')

    # Top Title Bar (y = 0..24)
    parts.append(
        '<text x="12" y="20" class="tg-title">TruthGuard System Architecture</text>'
    )
    parts.append(
        '<text x="1035" y="20" text-anchor="end" class="tg-subtitle">Offline Ingestion | Truth Ledger &amp; Models | Online Answering</text>'
    )

    # =========================================================================
    # Lane Containers (with clean 28-30px inter-lane bands for arrow labels)
    # =========================================================================
    # Lane 1: Offline Ingestion (y = 26..226)
    parts.append(
        '<rect x="8" y="26" width="1031" height="200" rx="8" fill="#f0fdfa" stroke="#99f6e4" stroke-width="1.4"/>'
    )
    parts.append(
        '<text x="18" y="43" class="tg-lane-hdr" fill="#0f766e">LANE 1: OFFLINE INGESTION</text>'
    )

    # Lane 2: Storage & Models (y = 252..382)
    parts.append(
        '<rect x="8" y="252" width="1031" height="130" rx="8" fill="#faf5ff" stroke="#ddd6fe" stroke-width="1.4"/>'
    )
    parts.append(
        '<text x="18" y="268" class="tg-lane-hdr" fill="#5b21b6">LANE 2: STORAGE &amp; MODELS</text>'
    )

    # Lane 3: Online Answering (y = 422..618)
    parts.append(
        '<rect x="8" y="422" width="1031" height="196" rx="8" fill="#f0fdfa" stroke="#99f6e4" stroke-width="1.4"/>'
    )
    parts.append(
        '<text x="18" y="438" class="tg-lane-hdr" fill="#0f766e">LANE 3: ONLINE ANSWERING</text>'
    )

    # =========================================================================
    # LANE 1 BLOCKS
    # Row 1A (y=48..122, h=74): Upload API -> Parsers -> Chunker -> Proposer
    # =========================================================================
    parts.append(
        _block(
            16,
            48,
            196,
            74,
            "Upload API",
            [
                ("mono", "api/main.py:"),
                ("mono", "ingest_endpoint()"),
                ("sans", "Accepts PDF/DOCX/TXT."),
            ],
            kind="code",
        )
    )
    parts.append(
        _block(
            280,
            48,
            204,
            74,
            "Parsers",
            [
                ("mono", "ingestion/parsers.py:"),
                ("mono", "parse_document()"),
                ("sans", "Extracts text + SHA-256."),
            ],
            kind="code",
        )
    )
    parts.append(
        _block(
            552,
            48,
            204,
            74,
            "Chunker",
            [
                ("mono", "ingestion/chunker.py:"),
                ("mono", "chunk_document()"),
                ("sans", "Splits 300-900c spans."),
            ],
            kind="code",
        )
    )
    parts.append(
        _block(
            822,
            48,
            209,
            74,
            "Proposer",
            [
                ("mono", "ingestion/proposer.py:"),
                ("mono", "propose_claims()"),
                ("sans", "Proposes JSON claims."),
            ],
            kind="code",
        )
    )

    # Row 1B (y=144..218, h=74): Supersession <- Embedder <- Verifier
    parts.append(
        _block(
            16,
            144,
            228,
            74,
            "Supersession",
            [
                ("mono", "ingestion/supersession.py:"),
                ("mono", "run_supersession()"),
                ("sans", "Links overrides & conflicts."),
            ],
            kind="code",
        )
    )
    parts.append(
        _block(
            300,
            144,
            318,
            74,
            "Embedder & Key Merge",
            [
                ("mono", "ledger/embeddings.py: embed"),
                ("mono", "query_analysis: resolve_canonical_key"),
                ("sans", "Embeds 384d; merges keys (>=0.85)."),
            ],
            kind="code",
        )
    )
    parts.append(
        _block(
            688,
            144,
            208,
            74,
            "Verifier",
            [
                ("mono", "ingestion/verifier.py:"),
                ("mono", "verify_claim()"),
                ("sans", "Verifies quote, value, dates."),
            ],
            kind="code",
        )
    )

    # =========================================================================
    # LANE 2 BLOCKS (y=276..384, h=108)
    # =========================================================================
    px, py, pw, ph = 16.0, 273.0, 366.0, 105.0
    pdb = PALETTE["db"]
    parts.extend(
        [
            "<g>",
            f'  <rect x="{px:.1f}" y="{py:.1f}" width="{pw:.1f}" height="{ph:.1f}" rx="7" fill="{pdb["fill"]}" stroke="{pdb["stroke"]}" stroke-width="1.8"/>',
            f'  <path d="M {px:.1f} {py + 21:.1f} L {px:.1f} {py + 7:.1f} Q {px:.1f} {py:.1f} {px + 7:.1f} {py:.1f} L {px + pw - 7:.1f} {py:.1f} Q {px + pw:.1f} {py:.1f} {px + pw:.1f} {py + 7:.1f} L {px + pw:.1f} {py + 21:.1f} Z" fill="{pdb["header"]}"/>',
            f'  <text x="{px + 9:.1f}" y="{py + 16.5:.1f}" class="tg-box-title" fill="#ffffff">Postgres Truth Ledger (pgvector)</text>',
            f'  <text x="{px + 9:.1f}" y="{py + 37:.1f}" class="tg-body" fill="{pdb["text"]}">Stores claims, 384d HNSW, GIN &amp; audits:</text>',
            f'  <text x="{px + 9:.1f}" y="{py + 56:.1f}" class="tg-mono" fill="{pdb["cite"]}">documents</text>',
            f'  <text x="{px + 9:.1f}" y="{py + 74:.1f}" class="tg-mono" fill="{pdb["cite"]}">chunks</text>',
            f'  <text x="{px + 9:.1f}" y="{py + 92:.1f}" class="tg-mono" fill="{pdb["cite"]}">claims</text>',
            f'  <text x="{px + 96:.1f}" y="{py + 56:.1f}" class="tg-mono" fill="{pdb["cite"]}">supersession_links</text>',
            f'  <text x="{px + 96:.1f}" y="{py + 74:.1f}" class="tg-mono" fill="{pdb["cite"]}">rejected_claims</text>',
            f'  <text x="{px + 96:.1f}" y="{py + 92:.1f}" class="tg-mono" fill="{pdb["cite"]}">alembic_version</text>',
            f'  <text x="{px + 252:.1f}" y="{py + 56:.1f}" class="tg-mono" fill="{pdb["cite"]}">critic_runs</text>',
            f'  <text x="{px + 252:.1f}" y="{py + 74:.1f}" class="tg-mono" fill="{pdb["cite"]}">resolver_runs</text>',
            "</g>",
        ]
    )

    parts.append(
        _block(
            392,
            273,
            194,
            105,
            "Local CPU Models",
            [
                ("mono", "embeddings.py: embed"),
                ("mono", "nli_check.py"),
                ("sans", "Embeds BGE-Small (384d);"),
                ("sans", "Scores NLI DeBERTa-v3."),
            ],
            kind="model",
            first_y_offset=37.0,
            line_step=17.0,
        )
    )
    parts.append(
        _block(
            594,
            273,
            174,
            105,
            "Not Implemented",
            [
                ("sans", "Not implemented:"),
                ("sans", "Omits API Auth/RBAC,"),
                ("sans", "Omits /llm/status UI,"),
                ("sans", "Omits async job queue."),
            ],
            kind="planned",
            dashed=True,
            first_y_offset=37.0,
            line_step=17.0,
        )
    )
    parts.append(
        _block(
            776,
            273,
            255,
            105,
            "LLM Provider Chain",
            [
                ("mono", "llm_provider.py:"),
                ("mono", "execute_llm_with_fallback()"),
                ("sans", "Proposes only (0 ledger writes)."),
                ("sans", "Routes Gemini -> OpenRouter ->"),
                ("sans", "Anthropic."),
            ],
            kind="model",
            first_y_offset=35.0,
            line_step=15.5,
        )
    )

    # =========================================================================
    # LANE 3 BLOCKS
    # Row 3A (y=443..517, h=74): Question & /ask -> Retriever -> Synthesizer
    # =========================================================================
    parts.append(
        _block(
            16,
            443,
            244,
            74,
            "Question & /ask",
            [
                ("mono", "api/main.py: ask_endpoint"),
                ("sans", "Accepts question, as_of, scope;"),
                ("sans", "Persists critic & resolver runs."),
            ],
            kind="code",
        )
    )
    parts.append(
        _block(
            336,
            443,
            282,
            74,
            "Retriever",
            [
                ("mono", "retrieval/retriever.py: retrieve"),
                ("sans", "Maps keys (sim>=0.76);"),
                ("sans", "Runs Hybrid RRF (k=60) + pull."),
            ],
            kind="code",
        )
    )
    parts.append(
        _block(
            710,
            443,
            321,
            74,
            "Synthesizer",
            [
                ("mono", "synthesis/synthesizer.py: synthesize"),
                ("sans", "Drafts [S1..S20] claims JSON;"),
                ("sans", "Preserves conflicts (no winner)."),
            ],
            kind="code",
        )
    )

    # Row 3B (y=541..616, h=75): Response UI <- Resolver <- Critic
    parts.append(
        _block(
            16,
            541,
            254,
            75,
            "Response UI (React)",
            [
                ("mono", "SearchPage / ResolutionPanel /"),
                ("mono", "CriticReviewPanel"),
                ("sans", "Displays winner, trail & findings."),
            ],
            kind="model",
        )
    )
    parts.append(
        _block(
            344,
            541,
            254,
            75,
            "Resolver (Authority)",
            [
                ("mono", "resolver/resolver.py: resolve"),
                ("sans", "Applies Steps 1-8 rules (0 LLM);"),
                ("sans", "Picks winner or NEEDS_REVIEW."),
            ],
            kind="code",
        )
    )

    # Critic container (x=672..1031, y=541..616, w=359, h=75) enclosing 5 sub-blocks
    cx, cy, cw, ch = 672.0, 541.0, 359.0, 75.0
    pcd = PALETTE["code"]
    parts.extend(
        [
            "<g>",
            f'  <rect x="{cx:.1f}" y="{cy:.1f}" width="{cw:.1f}" height="{ch:.1f}" rx="7" fill="{pcd["fill"]}" stroke="{pcd["stroke"]}" stroke-width="1.8"/>',
            f'  <path d="M {cx:.1f} {cy + 21:.1f} L {cx:.1f} {cy + 7:.1f} Q {cx:.1f} {cy:.1f} {cx + 7:.1f} {cy:.1f} L {cx + cw - 7:.1f} {cy:.1f} Q {cx + cw:.1f} {cy:.1f} {cx + cw:.1f} {cy + 7:.1f} L {cx + cw:.1f} {cy + 21:.1f} Z" fill="{pcd["header"]}"/>',
            f'  <text x="{cx + 9:.1f}" y="{cy + 16.5:.1f}" class="tg-box-title" fill="#ffffff">Red-Team Critic (Audits 5 checks)</text>',
            f'  <text x="{cx + 9:.1f}" y="{cy + 36.0:.1f}" class="tg-mono" fill="{pcd["cite"]}">critic/critic.py: critique, critic/loop.py</text>',
        ]
    )
    sub_blocks = [
        ("1.Pull", 56.0),
        ("2.NLI", 52.0),
        ("3.Num", 58.0),
        ("4.Cite", 56.0),
        ("5.Unsupp", 76.0),
    ]
    sx = cx + 10.0
    sy = cy + 44.0
    for lbl, sw in sub_blocks:
        parts.append(
            f'  <rect x="{sx:.1f}" y="{sy:.1f}" width="{sw:.1f}" height="24.0" rx="4" fill="#ffffff" stroke="#0f766e" stroke-width="1.3"/>'
        )
        parts.append(
            f'  <text x="{sx + sw / 2:.1f}" y="{sy + 17.0:.1f}" text-anchor="middle" class="tg-subbox">{escape(lbl)}</text>'
        )
        sx += sw + 10.5
    parts.append("</g>")

    # =========================================================================
    # ARROWS WITH OPAQUE WHITE-BACKED LABELS
    # =========================================================================
    # Lane 1 horizontal & serpentine arrows
    parts.append(_arrow_path("M 212 85 L 280 85", "Upload", 246, 90, kind="code", label_w=54))
    parts.append(_arrow_path("M 484 85 L 552 85", "Text", 518, 90, kind="code", label_w=40))
    parts.append(_arrow_path("M 756 85 L 822 85", "Spans", 789, 90, kind="code", label_w=50))
    # Proposer -> Verifier
    parts.append(
        _arrow_path(
            "M 926 122 L 926 181 L 896 181",
            "JSON",
            926,
            158,
            kind="code",
            label_w=44,
        )
    )
    # Verifier -> Embedder
    parts.append(_arrow_path("M 688 181 L 618 181", "Claims", 653, 186, kind="code", label_w=52))
    # Embedder -> Supersession
    parts.append(_arrow_path("M 300 181 L 244 181", "Claims", 272, 186, kind="code", label_w=52))

    # Lane 1 <-> Lane 2 arrows (labels sit in the y=226..252 inter-lane gap, OUTSIDE containers)
    parts.append(
        _arrow_path(
            "M 994 122 L 994 273",
            "JSON",
            994,
            245,
            kind="model",
            dashed=True,
            label_w=44,
        )
    )
    parts.append(
        _arrow_path(
            "M 490 218 L 490 273",
            "Vectors",
            490,
            245,
            kind="model",
            label_w=56,
        )
    )
    parts.append(
        _arrow_path(
            "M 342 218 L 342 273",
            "Rows",
            342,
            245,
            kind="db",
            label_w=44,
        )
    )
    parts.append(
        _arrow_path(
            "M 132 218 L 132 273",
            "Rows",
            132,
            245,
            kind="db",
            label_w=44,
        )
    )

    # Lane 3 Row 3A arrows
    parts.append(_arrow_path("M 260 480 L 336 480", "Query", 309, 485, kind="code", label_w=46))
    parts.append(_arrow_path("M 618 480 L 710 480", "Evidence", 658, 485, kind="code", label_w=64))

    # Synthesizer -> Critic (Draft) & Critic -> Synthesizer (Revision loop)
    parts.append(_arrow_path("M 744 517 L 744 541", "Draft", 744, 534, kind="code", label_w=42))
    parts.append(
        _arrow_path(
            "M 918 541 Q 948 529 918 517",
            "Revises if ERROR (<=2 rounds)",
            918,
            534,
            kind="loop",
            dashed=True,
            label_w=206,
        )
    )

    # Lane 3 Row 3B arrows
    parts.append(_arrow_path("M 672 579 L 598 579", "Checked", 635, 584, kind="code", label_w=62))
    parts.append(_arrow_path("M 344 579 L 270 579", "Resolved", 307, 584, kind="code", label_w=64))

    # Lane 2 <-> Lane 3 arrows (38px corridor y=382..422: upper labels y=400, Findings bus y=414)
    # Critic -> Postgres FIRST (bus at y=414, label between x=358 and x=514 so zero overlap)
    parts.append(
        _arrow_path(
            "M 698 541 L 698 414 L 316 414 L 316 378",
            "Findings",
            434,
            417,
            kind="db",
            label_w=62,
        )
    )
    parts.append(
        _arrow_path(
            "M 358 378 L 358 443",
            "Rows",
            358,
            400,
            kind="db",
            label_w=44,
        )
    )
    parts.append(
        _arrow_path(
            "M 514 378 L 514 443",
            "Vectors",
            514,
            400,
            kind="model",
            label_w=56,
        )
    )
    parts.append(
        _arrow_path(
            "M 898 378 L 898 443",
            "JSON",
            898,
            400,
            kind="model",
            dashed=True,
            label_w=44,
        )
    )
    # Postgres -> Resolver (clean vertical drop at x=274, left of Query pill)
    parts.append(
        _arrow_path(
            "M 274 378 L 274 555 L 344 555",
            "Rows",
            274,
            400,
            kind="db",
            label_w=44,
        )
    )
    # Local CPU Models -> Critic (2.NLI scores along bus y=394 and corridor x=626)
    parts.append(
        _arrow_path(
            "M 564 378 L 564 394 L 626 394 L 626 555 L 672 555",
            "NLI",
            602,
            400,
            kind="model",
            label_w=36,
        )
    )

    # =========================================================================
    # LEGEND + FOOTER BAR (y = 622..648)
    # =========================================================================
    ly = 625
    legend_items = [
        ("code", "Code / Pipeline", 16),
        ("db", "Postgres Ledger", 156),
        ("model", "LLM / CPU / UI", 302),
        ("planned", "Not Built", 444),
    ]
    for kind, lbl, lx in legend_items:
        p = PALETTE[kind]
        dash = ' stroke-dasharray="4,3"' if kind == "planned" else ""
        parts.append(
            f'<rect x="{lx}" y="{ly}" width="18" height="14" rx="3" fill="{p["fill"]}" stroke="{p["stroke"]}" stroke-width="1.6"{dash}/>'
        )
        parts.append(
            f'<text x="{lx + 24}" y="{ly + 12.5}" class="tg-legend">{escape(lbl)}</text>'
        )

    parts.append(
        f'<text x="{W - 12}" y="{ly + 12.5}" text-anchor="end" class="tg-footer">Git {escape(git_hash)} ({escape(commit_date)}) | Built {escape(build_date)}</text>'
    )
    parts.append("</svg>")
    return "\n".join(parts)


def build_erd_summary_svg(facts: dict[str, Any]) -> str:
    """Build compact Page 2 ERD (`viewBox="0 0 490 408"`) with all 8 real tables & >=14.8px text."""
    W, H = 490, 408
    db = facts.get("database_schema", {})
    tables_by_name = {t["name"]: t for t in db.get("tables", [])}
    alembic_ver = str(db.get("alembic_version") or "0005_resolver_runs")
    alembic_short = alembic_ver.split("_")[0] if "_" in alembic_ver else alembic_ver

    def _row_tag(tname: str) -> str:
        t = tables_by_name.get(tname)
        if not t:
            return ""
        return f"{t.get('row_count', 0)}r"

    p = PALETTE["db"]
    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="TruthGuard Database ERD Summary">',
        "<defs>",
        "  <style>",
        '    .erd-title { font-family: "Segoe UI", Arial, sans-serif; font-size: 15px; font-weight: 700; fill: #ffffff; }',
        '    .erd-cnt { font-family: "Segoe UI", Arial, sans-serif; font-size: 14.8px; font-weight: 600; fill: #ede9fe; }',
        '    .erd-col { font-family: "Consolas", "Courier New", monospace; font-size: 14.8px; fill: #1e1b4b; }',
        '    .erd-key { font-family: "Consolas", "Courier New", monospace; font-size: 14.8px; font-weight: 700; fill: #4c1d95; }',
        '    .erd-lbl { font-family: "Segoe UI", Arial, sans-serif; font-size: 14.8px; font-weight: 700; fill: #6d28d9; }',
        "  </style>",
        '  <marker id="erd-arrow" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">'
        '<path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="#6d28d9"/></marker>',
        "</defs>",
        f'<rect x="0" y="0" width="{W}" height="{H}" fill="#ffffff"/>',
    ]

    def _table_card(
        x: float,
        y: float,
        w: float,
        h: float,
        name: str,
        rows: list[tuple[bool, str]],
    ) -> None:
        parts.append("<g>")
        parts.append(
            f'  <rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="6" fill="{p["fill"]}" stroke="{p["stroke"]}" stroke-width="1.6"/>'
        )
        parts.append(
            f'  <path d="M {x:.1f} {y + 22:.1f} L {x:.1f} {y + 6:.1f} Q {x:.1f} {y:.1f} {x + 6:.1f} {y:.1f} L {x + w - 6:.1f} {y:.1f} Q {x + w:.1f} {y:.1f} {x + w:.1f} {y + 6:.1f} L {x + w:.1f} {y + 22:.1f} Z" fill="{p["header"]}"/>'
        )
        parts.append(
            f'  <text x="{x + 8:.1f}" y="{y + 16.5:.1f}" class="erd-title">{escape(name)}</text>'
        )
        cnt = _row_tag(name)
        if cnt:
            parts.append(
                f'  <text x="{x + w - 7:.1f}" y="{y + 16.5:.1f}" text-anchor="end" class="erd-cnt">{escape(cnt)}</text>'
            )
        cy = y + 37.0
        for is_key, text in rows:
            cls = "erd-key" if is_key else "erd-col"
            parts.append(
                f'  <text x="{x + 8:.1f}" y="{cy:.1f}" class="{cls}">{escape(text)}</text>'
            )
            cy += 16.5
        parts.append("</g>")

    # Compact vertical layout fitting 408 SVG height so Page 2 Alembic table has zero overflow
    _table_card(
        4,
        4,
        201,
        78,
        "documents",
        [
            (True, "PK doc_id (uuid)"),
            (True, "UQ content_hash"),
            (False, "title, doc_type, dates"),
        ],
    )
    _table_card(
        4,
        102,
        201,
        96,
        "chunks",
        [
            (True, "PK chunk_id (uuid)"),
            (True, "FK doc_id -> docs"),
            (False, "vec(384) HNSW"),
            (False, "tsv GIN | start/end"),
        ],
    )
    _table_card(
        4,
        212,
        201,
        64,
        "rejected_claims",
        [
            (True, "PK id | FK doc_id"),
            (False, "raw_json, reason"),
        ],
    )
    _table_card(
        4,
        290,
        201,
        112,
        "critic_runs",
        [
            (True, "PK id | status, rounds"),
            (False, "report, final_draft"),
            (False, "as_of, scope"),
            (False, "llm_calls, created_at"),
        ],
    )

    _table_card(
        274,
        4,
        212,
        134,
        "claims",
        [
            (True, "PK claim_id (uuid)"),
            (True, "FK doc_id, FK chunk_id"),
            (False, "subject, pred, value"),
            (False, "vec(384) HNSW | tsv GIN"),
            (False, "scope, status, tier"),
            (False, "eff_from/to, quote"),
        ],
    )
    _table_card(
        274,
        158,
        212,
        96,
        "supersession_links",
        [
            (True, "PK id (uuid)"),
            (True, "FK new_claim_id"),
            (True, "FK old_claim_id"),
            (False, "link_type, confidence"),
        ],
    )
    _table_card(
        274,
        266,
        212,
        82,
        "resolver_runs",
        [
            (True, "PK id | overall_status"),
            (False, "report jsonb, scope"),
            (False, "as_of, created_at"),
        ],
    )
    _table_card(
        274,
        358,
        212,
        44,
        "alembic_version",
        [
            (True, f"PK version_num ({alembic_short})"),
        ],
    )

    # FK Connectors
    def _fk_edge(d: str, lbl: str, lx: float, ly: float, lw: float) -> None:
        parts.append(
            f'<path d="{d}" fill="none" stroke="#6d28d9" stroke-width="1.7" marker-end="url(#erd-arrow)"/>'
        )
        parts.append(
            f'<rect x="{lx - lw / 2:.1f}" y="{ly - 13.5:.1f}" width="{lw:.1f}" height="18.0" rx="3" fill="#ffffff" fill-opacity="0.95"/>'
        )
        parts.append(
            f'<text x="{lx:.1f}" y="{ly:.1f}" text-anchor="middle" class="erd-lbl">{escape(lbl)}</text>'
        )

    # documents -> claims (doc_id)
    _fk_edge("M 205 34 L 274 34", "doc_id", 239, 39, 46)
    # documents -> chunks (doc_id)
    _fk_edge("M 74 82 L 74 102", "doc_id", 110, 97, 46)
    # documents -> rejected_claims (doc_id) along x=212 (left of chunk_id pill)
    _fk_edge("M 205 64 L 212 64 L 212 242 L 205 242", "doc_id", 239, 194, 46)
    # chunks -> claims (chunk_id) centered at x=243
    _fk_edge("M 205 142 L 243 142 L 243 114 L 274 114", "chunk_id", 243, 132, 56)
    # claims -> supersession_links (new_claim_id, old_claim_id)
    parts.append(
        '<path d="M 334 138 L 334 158" fill="none" stroke="#6d28d9" stroke-width="1.7" marker-end="url(#erd-arrow)"/>'
    )
    parts.append(
        '<path d="M 426 138 L 426 158" fill="none" stroke="#6d28d9" stroke-width="1.7" marker-end="url(#erd-arrow)"/>'
    )
    parts.append(
        '<rect x="350" y="140.0" width="60" height="17" rx="3" fill="#ffffff" fill-opacity="0.95"/>'
    )
    parts.append(
        '<text x="380" y="153" text-anchor="middle" class="erd-lbl">new/old</text>'
    )

    parts.append("</svg>")
    return "\n".join(parts)


def _set_png_dpi(png_path: Path, dpi: int = 300) -> None:
    """Insert/replace the PNG pHYs chunk (11811 px/m for 300 DPI) cleanly using stdlib."""
    raw = png_path.read_bytes()
    png_sig = b"\x89PNG\r\n\x1a\n"
    if not raw.startswith(png_sig):
        raise ValueError(f"Not a valid PNG file: {png_path}")

    ppm = int(round(dpi / 0.0254))
    phys_data = struct.pack(">IIB", ppm, ppm, 1)
    phys_crc = zlib.crc32(b"pHYs" + phys_data) & 0xFFFFFFFF
    phys_chunk = (
        struct.pack(">I", len(phys_data))
        + b"pHYs"
        + phys_data
        + struct.pack(">I", phys_crc)
    )

    out = bytearray(png_sig)
    pos = len(png_sig)
    inserted = False
    while pos < len(raw):
        if pos + 8 > len(raw):
            raise ValueError(f"Truncated PNG chunk header in {png_path}")
        length = struct.unpack(">I", raw[pos : pos + 4])[0]
        ctype = raw[pos + 4 : pos + 8]
        chunk_end = pos + 12 + length
        if chunk_end > len(raw):
            raise ValueError(f"Truncated PNG chunk body in {png_path}")
        if ctype != b"pHYs":
            out.extend(raw[pos:chunk_end])
        if ctype == b"IHDR" and not inserted:
            out.extend(phys_chunk)
            inserted = True
        pos = chunk_end

    if not inserted:
        raise ValueError(f"IHDR chunk missing in {png_path}")
    png_path.write_bytes(bytes(out))


def _render_svg_via_playwright(
    svg_content: str,
    png_path: Path,
    width: int,
    height: int,
    scale_factor: float = 3.125,
) -> None:
    """Render SVG to PNG via workspace Playwright Chromium at the requested scale factor."""
    pw_path = _REPO_ROOT / "frontend" / "node_modules" / "playwright"
    if not pw_path.exists():
        raise FileNotFoundError(f"Playwright runtime not found at {pw_path}")

    node_script = """
const fs = require("fs");
const { chromium } = require(process.argv[1]);

(async () => {
  const svgPath = process.argv[2];
  const pngPath = process.argv[3];
  const width = Number(process.argv[4]);
  const height = Number(process.argv[5]);
  const scale = Number(process.argv[6]);
  const svgContent = fs.readFileSync(svgPath, "utf-8");

  const browser = await chromium.launch({ headless: true });
  try {
    const page = await browser.newPage({ deviceScaleFactor: scale });
    await page.setViewportSize({ width, height });
    const html = `<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8" />
<style>
  html, body {
    margin: 0;
    padding: 0;
    background: #ffffff;
    width: ${width}px;
    height: ${height}px;
    overflow: hidden;
  }
  svg {
    display: block;
    width: ${width}px;
    height: ${height}px;
  }
</style>
</head>
<body>${svgContent}</body>
</html>`;
    await page.setContent(html, { waitUntil: "load" });
    await page.screenshot({ path: pngPath, type: "png" });
  } finally {
    await browser.close();
  }
})().catch((err) => {
  console.error(err);
  process.exit(1);
});
"""
    svg_tmp = png_path.with_suffix(".svg")
    if not svg_tmp.exists():
        raise FileNotFoundError(f"Expected SVG at {svg_tmp}")

    proc = subprocess.run(
        [
            "node",
            "-e",
            node_script,
            str(pw_path),
            str(svg_tmp),
            str(png_path),
            str(width),
            str(height),
            str(scale_factor),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Playwright SVG render failed (rc={proc.returncode}): {proc.stderr or proc.stdout}"
        )


def _read_png_info(png_path: Path) -> tuple[int, int, int, int, int]:
    """Return `(width_px, height_px, ppm_x, ppm_y, unit)` from PNG IHDR + pHYs."""
    raw = png_path.read_bytes()
    pos = 8
    w = h = ppm_x = ppm_y = unit = 0
    while pos + 8 <= len(raw):
        length = struct.unpack(">I", raw[pos : pos + 4])[0]
        ctype = raw[pos + 4 : pos + 8]
        cdata = raw[pos + 8 : pos + 8 + length]
        if ctype == b"IHDR":
            w, h = struct.unpack(">II", cdata[:8])
        elif ctype == b"pHYs":
            ppm_x, ppm_y, unit = struct.unpack(">IIB", cdata)
        pos += 12 + length
    return w, h, ppm_x, ppm_y, unit


def write_and_render_block_diagram(
    facts: dict[str, Any], out_dir: Path
) -> tuple[Path, Path]:
    """Write `block_diagram.svg` and 300 DPI `block_diagram.png` into `out_dir`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    svg_path = out_dir / "block_diagram.svg"
    png_path = out_dir / "block_diagram.png"

    svg_content = build_block_diagram_svg(facts)
    svg_path.write_text(svg_content, encoding="utf-8")

    _render_svg_via_playwright(
        svg_content,
        png_path,
        width=1047,
        height=648,
        scale_factor=3.125,
    )
    _set_png_dpi(png_path, dpi=300)

    w, h, ppm_x, ppm_y, unit = _read_png_info(png_path)
    dpi_x = round(ppm_x * 0.0254, 2)
    dpi_y = round(ppm_y * 0.0254, 2)
    print(
        f"Rendered {png_path} ({w}x{h} px, pHYs={ppm_x}x{ppm_y} unit={unit} -> {dpi_x}x{dpi_y} DPI)"
    )
    return svg_path, png_path


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate TruthGuard summary block diagram (SVG + 300 DPI PNG) and verify ERD SVG."
    )
    parser.add_argument(
        "--facts",
        default=str(_REPO_ROOT / "DOCUMENTS" / "architecture" / "facts.json"),
    )
    parser.add_argument(
        "--out-dir",
        default=str(_REPO_ROOT / "docs" / "architecture"),
    )
    args = parser.parse_args()

    facts = json.loads(Path(args.facts).read_text(encoding="utf-8"))
    write_and_render_block_diagram(facts, Path(args.out_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
