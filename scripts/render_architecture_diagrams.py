"""Generate all 12 TruthGuard Low-Level Architecture diagrams as SVG (and PNG via Chromium Playwright).

Diagrams 03 (Module Dependency Graph), 04 (Database ERD), and 12 (POST /ask Request Lifecycle)
are synthesized programmatically from `DOCUMENTS/architecture/facts.json`.
Consistent color coding across all diagrams:
  - Database (Postgres, pgvector, tables, indexes): Purple (#f5f3ff / #6d28d9)
  - Application Code (modules, deterministic checks, rules, handlers): Teal (#ecfeff / #0f766e)
  - UI or AI Model / External Provider (React SPA, User, LLMs, local ML): Gray (#f8fafc / #475569)
  - Planned / Optional / Dashed (future work, unpolled endpoints, conditional paths): Dashed (#fafafa / #64748b)
"""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

_REPO_ROOT = Path(__file__).resolve().parent.parent
logger = logging.getLogger(__name__)

PALETTE = {
    "code": {
        "fill": "#ecfeff",
        "header": "#0f766e",
        "stroke": "#0f766e",
        "text": "#0f172a",
        "subtext": "#115e59",
        "badge_bg": "#ccfbf1",
        "badge_fg": "#0f766e",
    },
    "db": {
        "fill": "#f5f3ff",
        "header": "#6d28d9",
        "stroke": "#6d28d9",
        "text": "#1e1b4b",
        "subtext": "#5b21b6",
        "badge_bg": "#ede9fe",
        "badge_fg": "#6d28d9",
    },
    "ui": {
        "fill": "#f8fafc",
        "header": "#334155",
        "stroke": "#475569",
        "text": "#0f172a",
        "subtext": "#475569",
        "badge_bg": "#e2e8f0",
        "badge_fg": "#334155",
    },
    "planned": {
        "fill": "#fafafa",
        "header": "#64748b",
        "stroke": "#64748b",
        "text": "#334155",
        "subtext": "#64748b",
        "badge_bg": "#f1f5f9",
        "badge_fg": "#475569",
    },
}

ARROW_COLORS = {
    "code": "#0f766e",
    "db": "#6d28d9",
    "ui": "#475569",
    "dashed": "#64748b",
}


def _svg_open(width: int, height: int, title: str, subtitle: str = "") -> list[str]:
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" aria-label="{escape(title)}">',
        "<defs>",
        "  <style>",
        '    .tg-title { font-family: "Segoe UI", Arial, sans-serif; font-size: 20px; font-weight: 700; fill: #0f172a; }',
        '    .tg-sub { font-family: "Segoe UI", Arial, sans-serif; font-size: 13px; fill: #475569; }',
        '    .tg-box-title { font-family: "Segoe UI", Arial, sans-serif; font-size: 13.5px; font-weight: 700; }',
        '    .tg-box-line { font-family: "Segoe UI", Arial, sans-serif; font-size: 12px; }',
        '    .tg-mono { font-family: "Consolas", "Courier New", monospace; font-size: 11.2px; }',
        '    .tg-edge-label { font-family: "Segoe UI", Arial, sans-serif; font-size: 11.8px; font-weight: 600; paint-order: stroke; stroke: #ffffff; stroke-width: 6px; stroke-linejoin: round; }',
        '    .tg-badge { font-family: "Segoe UI", Arial, sans-serif; font-size: 10px; font-weight: 700; }',
        "  </style>",
    ]
    for kind, color in ARROW_COLORS.items():
        lines.append(
            f'  <marker id="arrow-{kind}" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
            f'<path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="{color}"/></marker>'
        )
    lines.append("</defs>")
    lines.append(f'<rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff" rx="6"/>')
    lines.append(f'<text x="24" y="34" class="tg-title">{escape(title)}</text>')
    if subtitle:
        lines.append(f'<text x="24" y="54" class="tg-sub">{escape(subtitle)}</text>')
    return lines


def _svg_legend(width: int, height: int) -> str:
    y = height - 32
    items = [
        ("code", "Code / Verification Logic"),
        ("db", "Database / Postgres + pgvector"),
        ("ui", "UI / LLM Provider / ML Model"),
        ("planned", "Optional / Conditional / Planned"),
    ]
    parts = [
        f'<line x1="20" y1="{y - 11}" x2="{width - 20}" y2="{y - 11}" stroke="#e2e8f0" stroke-width="1"/>'
    ]
    x = 24
    for kind, lbl in items:
        p = PALETTE[kind]
        dash = ' stroke-dasharray="4,3"' if kind == "planned" else ""
        parts.append(
            f'<rect x="{x}" y="{y}" width="18" height="14" rx="3" fill="{p["fill"]}" stroke="{p["stroke"]}" stroke-width="1.6"{dash}/>'
        )
        parts.append(
            f'<text x="{x + 25}" y="{y + 11}" style="font-family: Segoe UI, Arial, sans-serif; font-size: 11.5px; fill: #334155;">{escape(lbl)}</text>'
        )
        x += 250
    return "\n".join(parts) + "\n</svg>"


def _box(
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    lines: list[str] | None = None,
    *,
    kind: str = "code",
    badge: str = "",
    mono_lines: bool = False,
    title_size: float = 13.5,
) -> str:
    p = PALETTE[kind]
    dash = ' stroke-dasharray="6,4"' if kind == "planned" else ""
    hdr_h = 28
    # Fit badge neatly without ever colliding with header title
    bw = max(44.0, len(badge) * 6.2 + 12.0) if badge else 0.0
    est_title_w = len(title) * (title_size * 0.54)
    badge_in_header = bool(badge) and (est_title_w + bw + 26.0 <= w)

    eff_title_size = title_size
    if badge and not badge_in_header and est_title_w + 22 > w:
        eff_title_size = 12.2

    parts = [
        "<g>",
        f'  <rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="8" fill="{p["fill"]}" stroke="{p["stroke"]}" stroke-width="1.8"{dash}/>',
        f'  <path d="M {x:.1f} {y + hdr_h:.1f} L {x:.1f} {y + 8:.1f} Q {x:.1f} {y:.1f} {x + 8:.1f} {y:.1f} L {x + w - 8:.1f} {y:.1f} Q {x + w:.1f} {y:.1f} {x + w:.1f} {y + 8:.1f} L {x + w:.1f} {y + hdr_h:.1f} Z" fill="{p["header"]}"{dash}/>',
        f'  <text x="{x + 11:.1f}" y="{y + 19:.1f}" class="tg-box-title" style="font-size:{eff_title_size}px; fill:#ffffff;">{escape(title)}</text>',
    ]
    if badge_in_header:
        bx = x + w - bw - 8
        parts.append(
            f'  <rect x="{bx:.1f}" y="{y + 5:.1f}" width="{bw:.1f}" height="18" rx="4" fill="{p["badge_bg"]}"/>'
        )
        parts.append(
            f'  <text x="{bx + bw / 2:.1f}" y="{y + 17:.1f}" text-anchor="middle" class="tg-badge" fill="{p["badge_fg"]}">{escape(badge)}</text>'
        )

    body_lines = lines or []
    ly = y + hdr_h + 18
    cls = "tg-mono" if mono_lines else "tg-box-line"
    step = 15.8 if len(body_lines) <= 5 else 14.4
    for line in body_lines:
        if ly > y + h - (22 if (badge and not badge_in_header) else 6):
            break
        parts.append(
            f'  <text x="{x + 11:.1f}" y="{ly:.1f}" class="{cls}" fill="{p["text"]}">{escape(line)}</text>'
        )
        ly += step

    if badge and not badge_in_header:
        bx = x + w - bw - 8
        by = y + h - 22
        parts.append(
            f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="16" rx="4" fill="{p["badge_bg"]}"/>'
        )
        parts.append(
            f'  <text x="{bx + bw / 2:.1f}" y="{by + 11.5:.1f}" text-anchor="middle" class="tg-badge" fill="{p["badge_fg"]}">{escape(badge)}</text>'
        )
    parts.append("</g>")
    return "\n".join(parts)


def _arrow(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    label: str = "",
    *,
    kind: str = "code",
    dashed: bool = False,
    bend_x: float = 0.0,
    bend_y: float = 0.0,
    label_dx: float = 0.0,
    label_dy: float = -8.0,
    label_pos: float = 0.5,
    anchor: str = "middle",
) -> str:
    color = ARROW_COLORS["dashed"] if dashed else ARROW_COLORS.get(kind, "#0f766e")
    marker_id = "arrow-dashed" if dashed else f"arrow-{kind}"
    dash_attr = ' stroke-dasharray="6,4"' if dashed else ""
    if bend_x == 0.0 and bend_y == 0.0:
        d = f"M {x1:.1f} {y1:.1f} L {x2:.1f} {y2:.1f}"
        lx = x1 + (x2 - x1) * label_pos + label_dx
        ly = y1 + (y2 - y1) * label_pos + label_dy
    else:
        cx = (x1 + x2) / 2.0 + bend_x
        cy = (y1 + y2) / 2.0 + bend_y
        d = f"M {x1:.1f} {y1:.1f} Q {cx:.1f} {cy:.1f} {x2:.1f} {y2:.1f}"
        t = label_pos
        lx = ((1 - t) ** 2) * x1 + 2 * (1 - t) * t * cx + (t ** 2) * x2 + label_dx
        ly = ((1 - t) ** 2) * y1 + 2 * (1 - t) * t * cy + (t ** 2) * y2 + label_dy

    out = [
        f'<path d="{d}" fill="none" stroke="{color}" stroke-width="1.9"{dash_attr} marker-end="url(#{marker_id})"/>'
    ]
    if label:
        rect_w = max(36.0, len(label) * 6.55 + 12.0)
        if anchor == "start":
            rx = lx - 4.0
        elif anchor == "end":
            rx = lx - rect_w + 4.0
        else:
            rx = lx - rect_w / 2.0
        ry = ly - 11.5
        out.append(
            f'<rect x="{rx:.1f}" y="{ry:.1f}" width="{rect_w:.1f}" height="15.0" rx="3" fill="#ffffff" fill-opacity="0.95"/>'
        )
        out.append(
            f'<text x="{lx:.1f}" y="{ly:.1f}" text-anchor="{anchor}" class="tg-edge-label" style="stroke:none;" fill="{color}">{escape(label)}</text>'
        )
    return "\n".join(out)


# ==============================================================================
# Diagram 01: System Context
# ==============================================================================
def diagram_01_system_context(facts: dict[str, Any]) -> str:
    W, H = 1220, 625
    lines = _svg_open(
        W,
        H,
        "1. System Context Diagram",
        "External actors, React SPA, FastAPI backend, PostgreSQL+pgvector, local ML models, and external LLM providers",
    )

    lines.append(
        _box(
            24,
            232,
            200,
            130,
            "Policy Analyst",
            [
                "Uploads PDF/DOCX/TXT/MD",
                "Inspects Ledger & Conflicts",
                "Queries As-Of + Scope",
                "Verifies provenance spans",
            ],
            kind="ui",
            badge="Actor",
        )
    )
    lines.append(
        _box(
            306,
            215,
            222,
            165,
            "React 18 + Vite UI",
            [
                "http://localhost:3000",
                "5 Routes: /, /documents,",
                " /claims, /conflicts, /search",
                "AbortController + typed API",
                "Polls GET /health every 10s",
            ],
            kind="ui",
            badge="SPA",
        )
    )
    lines.append(
        _box(
            628,
            188,
            255,
            210,
            "FastAPI Backend",
            [
                "http://localhost:8000",
                "truthguard.api.main:app",
                "Ingest -> Retrieve -> Synthesize",
                "-> Red-Team Critic -> Resolver",
                "Shared Provider + Circuit Layer",
                "CORS: localhost:3000 & 5173",
            ],
            kind="code",
            badge="Python 3.11+",
        )
    )
    lines.append(
        _box(
            618,
            458,
            275,
            115,
            "PostgreSQL 16 + pgvector",
            [
                "truthguard_postgres :5432",
                "7 domain tables + alembic_version",
                "HNSW (384d cosine) & GIN (tsvector)",
                "SQLAlchemy 2.0 + psycopg v3",
            ],
            kind="db",
            badge="Ledger",
        )
    )
    lines.append(
        _box(
            980,
            88,
            216,
            132,
            "Gemini API",
            [
                "Primary LLM Provider",
                "gemini-3.5-flash-lite",
                "google-genai SDK",
                "JSON Schema MIME",
            ],
            kind="ui",
            badge="Primary LLM",
        )
    )
    lines.append(
        _box(
            980,
            238,
            216,
            132,
            "OpenRouter API",
            [
                "Free Text-Only Backup",
                "Nemotron Ultra / Lightning",
                "httpx OpenAI Chat API",
                "Startup catalog check",
            ],
            kind="ui",
            badge="Backup LLM",
        )
    )
    lines.append(
        _box(
            980,
            390,
            216,
            95,
            "Anthropic API",
            [
                "Auto-appended only if",
                "ANTHROPIC_API_KEY set",
            ],
            kind="planned",
            badge="Optional",
        )
    )
    lines.append(
        _box(
            300,
            458,
            255,
            115,
            "Local CPU ML Models",
            [
                "BAAI/bge-small-en-v1.5 (384d)",
                "SentenceTransformer embeddings",
                "cross-encoder/nli-deberta-v3-small",
                "Disk-cached CPU inference",
            ],
            kind="ui",
            badge="Local CPU",
        )
    )

    lines.append(_arrow(224, 297, 306, 297, "Browser UI", kind="ui", label_dy=-10))
    lines.append(_arrow(528, 297, 628, 297, "REST JSON", kind="code", label_dy=-10))
    lines.append(_arrow(755, 398, 755, 458, "SQL + pgvector", kind="db", label_dx=54))
    lines.append(_arrow(628, 365, 555, 480, "Embed & NLI", kind="ui", bend_y=12, label_dx=-16))
    lines.append(_arrow(883, 238, 980, 154, "Primary", kind="ui", label_dy=-10))
    lines.append(_arrow(883, 295, 980, 304, "Fallback", kind="ui", label_dy=-10))
    lines.append(_arrow(883, 355, 980, 436, "If Key Set", kind="code", dashed=True, label_dy=15))

    lines.append(_svg_legend(W, H))
    return "\n".join(lines)


# ==============================================================================
# Diagram 02: High-Level Pipeline
# ==============================================================================
def diagram_02_high_level_pipeline(facts: dict[str, Any]) -> str:
    W, H = 1260, 660
    lines = _svg_open(
        W,
        H,
        "2. End-to-End TruthGuard Architecture Pipeline",
        "Five implemented stages from offline ingestion to deterministic Authority Calculus resolution",
    )

    # Top row with 82px horizontal gaps
    lines.append(
        _box(
            24,
            88,
            242,
            182,
            "Step 1: Ingestion",
            [
                "parsers.py: PDF/DOCX/TXT/MD",
                "chunker.py: 300-900 char spans",
                "proposer.py: Extract claims JSON",
                "verifier.py: Exact span + value",
                "query_analysis: KEY_MERGE=0.85",
                "supersession.py: Explicit+implicit",
            ],
            kind="code",
            badge="Offline",
        )
    )
    lines.append(
        _box(
            348,
            88,
            242,
            182,
            "Truth Ledger",
            [
                "documents (SHA-256 hash)",
                "chunks (384d HNSW + tsv GIN)",
                "claims (offsets, raw_attribute,",
                "  tier 1-5, effective window, scope)",
                "supersession_links (DAG edges)",
                "rejected_claims (audit log)",
            ],
            kind="db",
            badge="Postgres",
        )
    )
    lines.append(
        _box(
            672,
            88,
            242,
            182,
            "Step 2: Retriever",
            [
                "query_analysis: Question -> keys",
                "KEY_MIN_SIMILARITY = 0.76",
                "search.py: Keyword + Vector RRF",
                "RRF_K=60, VECTOR_MIN=0.725",
                "As-of date & scope filters",
                "ledger_pull: Same-key + links",
            ],
            kind="code",
            badge="Hybrid+RRF",
        )
    )
    lines.append(
        _box(
            996,
            88,
            240,
            182,
            "Step 3: Synthesizer",
            [
                "synthesize(RetrievalResult)",
                "Aliases [S1..S20], <=20 claims",
                "Zero-evidence -> NO_EVIDENCE",
                "Code checks aliases & numbers",
                "Conflict-preserving (no winner)",
                "Revision loop MAX_ROUNDS = 2",
            ],
            kind="code",
            badge="JSON Only",
        )
    )

    # Bottom row with 82px horizontal gaps
    lines.append(
        _box(
            24,
            348,
            242,
            195,
            "Audit Logs & UI",
            [
                "critic_runs (audit JSONB)",
                "resolver_runs (audit JSONB)",
                "Never mutates claims/docs",
                "UI renders Final Answer above",
                "Draft & Critic Review below",
            ],
            kind="db",
            badge="Audit",
        )
    )
    lines.append(
        _box(
            348,
            348,
            262,
            195,
            "Step 5: Resolver",
            [
                "100% Deterministic (0 LLM calls)",
                "Reads live DB via ledger_pull()",
                "STATUS -> DATE -> SCOPE ->",
                "SUPERSESSION -> AUTHORITY -> RECENCY",
                "Disagreeing lower tiers flagged",
                "SCOPE_UNRESOLVED / NEEDS_REVIEW",
            ],
            kind="code",
            badge="Authority",
        )
    )
    lines.append(
        _box(
            692,
            348,
            272,
            195,
            "Step 4: Red-Team Critic",
            [
                "Check 4 Citation | Check 5 Unsupp",
                "Check 3 Numeric & Date normalize",
                "Check 2 NLI DeBERTa + Judge",
                "Check 1 Ledger Pull + 16 terms",
                "Rules: Key/Scope/Winner/Negation",
                "Loop <=2 rounds -> Final Cleanup",
            ],
            kind="code",
            badge="5 Checks",
        )
    )
    lines.append(
        _box(
            1026,
            365,
            210,
            148,
            "Repo Documentation Note",
            [
                "Architecture Deck (.pptx):",
                "Not present in repository.",
                "Steps 1-5 all implemented",
                "and verified in codebase.",
            ],
            kind="planned",
            badge="Repo State",
        )
    )

    lines.append(_arrow(266, 179, 348, 179, "Write", kind="db", label_dy=-10))
    lines.append(_arrow(590, 179, 672, 179, "Query", kind="db", label_dy=-10))
    lines.append(_arrow(914, 179, 996, 179, "Evidence", kind="code", label_dy=-10))
    lines.append(_arrow(1070, 270, 910, 348, "DraftAnswer", kind="code", label_dx=-28, label_dy=-8))
    lines.append(_arrow(964, 410, 1140, 270, "Findings + extra_ids (R2)", kind="dashed", dashed=True, bend_x=45, bend_y=45, label_pos=0.45, label_dx=-10))
    lines.append(_arrow(692, 445, 610, 445, "Checked", kind="code", label_dy=-10))
    lines.append(_arrow(348, 445, 266, 445, "Resolved", kind="db", label_dy=-10))
    lines.append(_arrow(469, 348, 469, 270, "Read Live Ledger", kind="db", dashed=True, label_dx=64))

    lines.append(_svg_legend(W, H))
    return "\n".join(lines)


# ==============================================================================
# Diagram 03: Module Dependency Graph (AST-Driven from facts.json)
# ==============================================================================
def diagram_03_module_dependency_graph(facts: dict[str, Any]) -> str:
    dep = facts["module_dependency_graph"]
    modules: dict[str, Any] = dep["modules"]
    edges: list[dict[str, Any]] = dep["edges"]

    # Include non-package modules plus package __init__ only if it has edges or substantial code
    active_mods = [
        m
        for m in sorted(modules.keys())
        if m != "truthguard" and (not modules[m]["path"].endswith("__init__.py") or modules[m]["loc"] > 60)
    ]

    l4_all = sorted(
        m
        for m in active_mods
        if m
        in {
            "truthguard.retrieval.search",
            "truthguard.retrieval.ledger_pull",
            "truthguard.retrieval.query_analysis",
            "truthguard.ingestion.chunker",
            "truthguard.ingestion.parsers",
            "truthguard.synthesis.schemas",
            "truthguard.critic.schemas",
            "truthguard.critic.config",
            "truthguard.resolver.schemas",
            "truthguard.resolver.config",
        }
    )
    l4a = l4_all[:5]
    l4b = l4_all[5:]

    layers: list[tuple[str, list[str], float]] = [
        ("LAYER 1: API ENTRYPOINT", ["truthguard.api.main"], 86.0),
        (
            "LAYER 2: ORCHESTRATION & GENERATION",
            sorted(
                m
                for m in active_mods
                if m
                in {
                    "truthguard.resolver.resolver",
                    "truthguard.critic.loop",
                    "truthguard.critic.critic",
                    "truthguard.synthesis.synthesizer",
                    "truthguard.ingestion.ingest",
                }
            ),
            204.0,
        ),
        (
            "LAYER 3: CHECKS, RULES & EXTRACTION",
            sorted(
                m
                for m in active_mods
                if m.startswith("truthguard.critic.checks.")
                or m
                in {
                    "truthguard.resolver.rules",
                    "truthguard.retrieval.retriever",
                    "truthguard.ingestion.proposer",
                    "truthguard.ingestion.verifier",
                    "truthguard.ingestion.supersession",
                }
            ),
            336.0,
        ),
        ("LAYER 4A: CONFIG & SCHEMAS", l4a, 468.0),
        ("LAYER 4B: PARSERS & SEARCH HELPERS", l4b, 594.0),
        (
            "LAYER 5: CORE INFRASTRUCTURE (LLM & POSTGRES)",
            sorted(
                m
                for m in active_mods
                if m
                in {
                    "truthguard.llm_provider",
                    "truthguard.ledger.models",
                    "truthguard.ledger.db",
                    "truthguard.ledger.embeddings",
                }
            ),
            730.0,
        ),
    ]

    placed = {m for _, ms, _ in layers for m in ms}
    for m in active_mods:
        if m not in placed:
            layers[3][1].append(m)

    W = 1320
    box_h = 54.0
    H = 860

    lines = _svg_open(
        W,
        H,
        "3. Module Dependency Graph (Generated from Python AST Imports)",
        f"{len(active_mods)} implementation modules, {len(edges)} internal truthguard.* import edges parsed via ast.parse()",
    )

    for lname, mods, y in layers:
        lines.append(
            f'<rect x="20" y="{y - 22}" width="{W - 40}" height="{box_h + 32}" rx="8" fill="#f8fafc" stroke="#e2e8f0" stroke-width="1"/>'
        )
        lines.append(
            f'<text x="32" y="{y - 7}" style="font-family: Segoe UI, Arial, sans-serif; font-size: 10.5px; font-weight: 700; fill: #64748b;">{escape(lname)}</text>'
        )

    pos: dict[str, tuple[float, float, float, float]] = {}
    for _, mods, y in layers:
        n = max(1, len(mods))
        avail_w = W - 76
        gap = 12 if n >= 8 else 20
        box_w = min(220.0, (avail_w - gap * (n - 1)) / n)
        total_w = n * box_w + (n - 1) * gap
        start_x = (W - total_w) / 2.0
        for j, m in enumerate(mods):
            x = start_x + j * (box_w + gap)
            pos[m] = (x, y, box_w, box_h)

    edge_count = 0
    for edge in edges:
        src = edge["from"]
        dst = edge["to"]
        if src not in pos or dst not in pos:
            continue
        x1, y1, w1, h1 = pos[src]
        x2, y2, w2, h2 = pos[dst]
        sx = x1 + w1 / 2.0
        sy = y1 + h1
        tx = x2 + w2 / 2.0
        ty = y2
        if abs(y1 - y2) < 5:
            cy = y1 - 22
            cx = (sx + tx) / 2.0
            d = f"M {sx:.1f} {y1:.1f} Q {cx:.1f} {cy:.1f} {tx:.1f} {y2:.1f}"
        elif sy > ty:
            d = f"M {sx:.1f} {y1:.1f} C {sx:.1f} {(y1 + ty) / 2:.1f}, {tx:.1f} {(y1 + ty) / 2:.1f}, {tx:.1f} {y2 + h2:.1f}"
        else:
            offset = ((edge_count % 5) - 2) * 4.5
            d = f"M {sx + offset:.1f} {sy:.1f} C {sx + offset:.1f} {(sy + ty) / 2:.1f}, {tx:.1f} {(sy + ty) / 2:.1f}, {tx:.1f} {ty:.1f}"

        stroke_c = "#94a3b8"
        if dst.startswith("truthguard.ledger"):
            stroke_c = "#8b5cf6"
        elif dst == "truthguard.llm_provider":
            stroke_c = "#475569"
        elif src.startswith("truthguard.api"):
            stroke_c = "#0f766e"
        lines.append(
            f'<path d="{d}" fill="none" stroke="{stroke_c}" stroke-width="1.25" stroke-opacity="0.56" marker-end="url(#arrow-ui)"/>'
        )
        edge_count += 1

    for _, mods, _ in layers:
        for m in mods:
            x, y, w, h = pos[m]
            info = modules[m]
            short = m.replace("truthguard.", "")
            if m.startswith("truthguard.ledger"):
                kind = "db"
            elif m == "truthguard.llm_provider":
                kind = "ui"
            else:
                kind = "code"
            p = PALETTE[kind]
            lines.append(
                f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="6" fill="{p["fill"]}" stroke="{p["stroke"]}" stroke-width="1.6"/>'
            )
            if "." in short and (len(short) > 16 or w < 150):
                parts = short.rsplit(".", 1)
                fsize = "10.0px" if w < 130 else "10.8px"
                lines.append(
                    f'<text x="{x + w / 2:.1f}" y="{y + 18:.1f}" text-anchor="middle" style="font-family: Consolas, monospace; font-size: {fsize}; font-weight: 700; fill: {p["subtext"]};">{escape(parts[0])}.</text>'
                )
                lines.append(
                    f'<text x="{x + w / 2:.1f}" y="{y + 32:.1f}" text-anchor="middle" style="font-family: Consolas, monospace; font-size: {fsize}; font-weight: 700; fill: {p["text"]};">{escape(parts[1])}</text>'
                )
            else:
                lines.append(
                    f'<text x="{x + w / 2:.1f}" y="{y + 25:.1f}" text-anchor="middle" style="font-family: Consolas, monospace; font-size: 11px; font-weight: 700; fill: {p["text"]};">{escape(short)}</text>'
                )
            lines.append(
                f'<text x="{x + w / 2:.1f}" y="{y + 46:.1f}" text-anchor="middle" style="font-family: Segoe UI, sans-serif; font-size: 9.8px; fill: #475569;">{info["loc"]} LOC</text>'
            )

    lines.append(_svg_legend(W, H))
    return "\n".join(lines)


# ==============================================================================
# Diagram 04: Database ERD (Live Postgres Schema from facts.json)
# ==============================================================================
def diagram_04_database_erd(facts: dict[str, Any]) -> str:
    db = facts["database_schema"]
    tables_by_name = {t["name"]: t for t in db["tables"]}

    layout_positions = {
        "documents": (28, 96, 332),
        "chunks": (468, 96, 336),
        "claims": (906, 96, 386),
        "rejected_claims": (28, 465, 332),
        "supersession_links": (468, 435, 336),
        "critic_runs": (28, 665, 332),
        "resolver_runs": (468, 660, 336),
        "alembic_version": (906, 745, 386),
    }

    W = 1320
    card_boxes: dict[str, tuple[float, float, float, float]] = {}

    def _compact_type(col: dict[str, Any]) -> str:
        t = col["udt_name"] if col["data_type"] == "USER-DEFINED" else col["data_type"]
        if t == "character varying" and col["max_length"]:
            t = f"varchar({col['max_length']})"
        elif t == "timestamp with time zone":
            t = "timestamptz"
        elif t == "double precision":
            t = "float8"
        if t == "vector":
            t = "vector(384)"
        return t

    svg_cards: list[str] = []
    for tname, (x, y, w) in layout_positions.items():
        tinfo = tables_by_name.get(tname)
        if not tinfo:
            continue
        pks = set(tinfo["primary_key"])
        fk_cols = {fk["column"] for fk in tinfo["foreign_keys"]}
        uniq_cols = {u["column"] for u in tinfo["unique_constraints"]}
        idx_summary = ", ".join(sorted({ix["using"] for ix in tinfo["indexes"]}))
        cols = tinfo["columns"]
        row_h = 16.5
        hdr_h = 30
        footer_h = 22 if idx_summary else 8
        h = hdr_h + 12 + len(cols) * row_h + footer_h
        card_boxes[tname] = (x, y, w, h)

        p = PALETTE["db"]
        svg_cards.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h:.1f}" rx="8" fill="{p["fill"]}" stroke="{p["stroke"]}" stroke-width="1.8"/>'
        )
        svg_cards.append(
            f'<path d="M {x} {y + hdr_h} L {x} {y + 8} Q {x} {y} {x + 8} {y} L {x + w - 8} {y} Q {x + w} {y} {x + w} {y + 8} L {x + w} {y + hdr_h} Z" fill="{p["header"]}"/>'
        )
        svg_cards.append(
            f'<text x="{x + 12}" y="{y + 20}" class="tg-box-title" fill="#ffffff">{escape(tname)}</text>'
        )
        cnt_lbl = f"{tinfo['row_count']} rows"
        svg_cards.append(
            f'<text x="{x + w - 12}" y="{y + 20}" text-anchor="end" style="font-family: Segoe UI, sans-serif; font-size: 11px; fill: #ede9fe;">{escape(cnt_lbl)}</text>'
        )

        cy = y + hdr_h + 16
        for col in cols:
            cname = col["name"]
            tags = []
            if cname in pks:
                tags.append("PK")
            if cname in fk_cols:
                tags.append("FK")
            if cname in uniq_cols:
                tags.append("UQ")
            if col["is_generated"] == "ALWAYS":
                tags.append("GEN")
            tag_str = f"[{','.join(tags)}] " if tags else ""
            null_mark = "?" if col["nullable"] else ""
            ctype = _compact_type(col) + null_mark
            col_color = "#4c1d95" if (cname in pks or cname in fk_cols) else "#1e1b4b"
            svg_cards.append(
                f'<text x="{x + 10}" y="{cy:.1f}" class="tg-mono" style="font-size:11px; font-weight:{"700" if tags else "400"};" fill="{col_color}">{escape(tag_str + cname)}</text>'
            )
            svg_cards.append(
                f'<text x="{x + w - 10}" y="{cy:.1f}" text-anchor="end" class="tg-mono" style="font-size:10.5px;" fill="#5b21b6">{escape(ctype)}</text>'
            )
            cy += row_h

        if idx_summary:
            svg_cards.append(
                f'<line x1="{x + 8}" y1="{y + h - 22:.1f}" x2="{x + w - 8}" y2="{y + h - 22:.1f}" stroke="#ddd6fe" stroke-width="1"/>'
            )
            svg_cards.append(
                f'<text x="{x + 10}" y="{y + h - 7:.1f}" style="font-family: Segoe UI, sans-serif; font-size: 10px; fill: #5b21b6;">Indexes ({len(tinfo["indexes"])}): {escape(idx_summary)}</text>'
            )

    max_bottom = max(y + h for (_, y, _, h) in card_boxes.values()) if card_boxes else 800
    H = int(max(875, max_bottom + 65))
    ext_list = ", ".join(f"{e['extname']} {e['extversion']}" for e in db["extensions"])
    lines = _svg_open(
        W,
        H,
        "4. Database Entity-Relationship Diagram (Live Postgres Schema)",
        f"Extensions: {ext_list} | Alembic head: {db['alembic_version']} | Generated from information_schema + pg_indexes",
    )

    if "documents" in card_boxes and "chunks" in card_boxes:
        dx, dy, dw, _ = card_boxes["documents"]
        cx, cy, _, _ = card_boxes["chunks"]
        lines.append(_arrow(dx + dw, dy + 72, cx, cy + 72, "doc_id (1:N)", kind="db", label_dy=-9))
    if "chunks" in card_boxes and "claims" in card_boxes:
        cx, cy, cw, _ = card_boxes["chunks"]
        clx, cly, _, _ = card_boxes["claims"]
        lines.append(_arrow(cx + cw, cy + 72, clx, cly + 88, "chunk_id", kind="db", label_dy=-9))
    if "documents" in card_boxes and "claims" in card_boxes:
        dx, dy, dw, _ = card_boxes["documents"]
        clx, cly, clw, _ = card_boxes["claims"]
        lines.append(
            f'<path d="M {dx + dw / 2:.1f} {dy:.1f} L {dx + dw / 2:.1f} 80 L {clx + clw / 2:.1f} 80 L {clx + clw / 2:.1f} {cly:.1f}" fill="none" stroke="#6d28d9" stroke-width="1.8" marker-end="url(#arrow-db)"/>'
        )
        lines.append(
            '<text x="645" y="75" text-anchor="middle" class="tg-edge-label" fill="#6d28d9">documents.doc_id -> claims.doc_id (1:N CASCADE)</text>'
        )
    if "documents" in card_boxes and "rejected_claims" in card_boxes:
        dx, dy, dw, dh = card_boxes["documents"]
        rx, ry, rw, _ = card_boxes["rejected_claims"]
        lines.append(_arrow(rx + rw / 2, dy + dh, rx + rw / 2, ry, "doc_id (CASCADE)", kind="db", label_dx=58))
    if "claims" in card_boxes and "supersession_links" in card_boxes:
        clx, cly, clw, clh = card_boxes["claims"]
        sx, sy, sw, _ = card_boxes["supersession_links"]
        lines.append(
            f'<path d="M {clx:.1f} {cly + clh - 90:.1f} L {sx + sw + 38:.1f} {cly + clh - 90:.1f} L {sx + sw + 38:.1f} {sy + 68:.1f} L {sx + sw:.1f} {sy + 68:.1f}" fill="none" stroke="#6d28d9" stroke-width="1.7" marker-end="url(#arrow-db)"/>'
        )
        lines.append(
            f'<text x="{sx + sw + 52:.1f}" y="{sy + 42:.1f}" text-anchor="middle" class="tg-edge-label" fill="#6d28d9">new/old</text>'
        )
        lines.append(
            f'<text x="{sx + sw + 52:.1f}" y="{sy + 56:.1f}" text-anchor="middle" class="tg-edge-label" fill="#6d28d9">claim_id</text>'
        )

    lines.extend(svg_cards)
    lines.append(_svg_legend(W, H))
    return "\n".join(lines)


# ==============================================================================
# Diagram 05: Ingestion Sequence Diagram
# ==============================================================================
def diagram_05_ingestion_sequence(facts: dict[str, Any]) -> str:
    W, H = 1180, 740
    lines = _svg_open(
        W,
        H,
        "5. Ingestion Sequence Diagram (Upload / CLI -> Verified Ledger)",
        "Functions across truthguard/ingestion/ showing SHA-256 skip, chunking, LLM proposal, deterministic verification & links",
    )

    actors = [
        (88, "Caller / /ingest", "ui"),
        (256, "ingest.py", "code"),
        (428, "parsers & chunker", "code"),
        (612, "proposer + llm_provider", "ui"),
        (798, "verifier.py", "code"),
        (960, "supersession & keys", "code"),
        (1095, "Postgres Ledger", "db"),
    ]
    top_y, bot_y = 85, H - 52
    for ax, label, kind in actors:
        p = PALETTE[kind]
        lines.append(
            f'<rect x="{ax - 74}" y="{top_y}" width="148" height="36" rx="6" fill="{p["fill"]}" stroke="{p["stroke"]}" stroke-width="1.7"/>'
        )
        lines.append(
            f'<text x="{ax}" y="{top_y + 22}" text-anchor="middle" class="tg-box-title" style="font-size:11.8px;" fill="{p["text"]}">{escape(label)}</text>'
        )
        lines.append(
            f'<line x1="{ax}" y1="{top_y + 36}" x2="{ax}" y2="{bot_y}" stroke="{p["stroke"]}" stroke-width="1.4" stroke-dasharray="4,4"/>'
        )

    steps = [
        (150, 88, 256, "ingest_file(path, meta)", "code"),
        (192, 256, 428, "parse_document() -> ParsedDoc(hash)", "code"),
        (234, 256, 1095, "SELECT documents WHERE content_hash=?", "db"),
        (276, 1095, 256, "Existing -> return skipped=True", "dashed"),
        (318, 256, 428, "chunk_document(300..900) + embed()", "code"),
        (360, 256, 1095, "INSERT Document & DocumentChunk[]", "db"),
        (405, 256, 612, "propose_claims() [disk cache / fallback LLM]", "ui"),
        (447, 612, 256, "Extraction.claims (JSON validated)", "ui"),
        (490, 256, 798, "verify_claim(): span -> value -> schema -> dedup", "code"),
        (532, 798, 612, "Optional retry_with_feedback() on QUOTE_NOT_FOUND", "dashed"),
        (574, 798, 1095, "Reject -> INSERT rejected_claims", "db"),
        (616, 256, 960, "resolve_canonical_key() (KEY_MERGE_MIN=0.85) + embed()", "code"),
        (656, 256, 960, "run_supersession(): explicit + implicit links -> commit()", "db"),
    ]
    for y, x1, x2, lbl, kind in steps:
        is_dash = kind == "dashed"
        ak = "ui" if kind == "ui" else ("db" if kind == "db" else "code")
        lines.append(_arrow(x1, y, x2, y, lbl, kind=ak, dashed=is_dash, label_dy=-7))

    lines.append(_svg_legend(W, H))
    return "\n".join(lines)


# ==============================================================================
# Diagram 06: Retrieval Sequence Diagram
# ==============================================================================
def diagram_06_retrieval_sequence(facts: dict[str, Any]) -> str:
    W, H = 1200, 700
    lines = _svg_open(
        W,
        H,
        "6. Hybrid Retrieval & Filtering Sequence Diagram",
        "Functions across truthguard/retrieval/: QueryPlan key mapping, keyword+vector RRF search, relevance floors, ledger_pull",
    )

    actors = [
        (110, "Caller / /retrieve", "ui"),
        (305, "retriever.py", "code"),
        (515, "query_analysis.py", "code"),
        (725, "search.py", "code"),
        (925, "ledger_pull.py", "code"),
        (1090, "Postgres + BGE", "db"),
    ]
    top_y, bot_y = 85, H - 52
    for ax, label, kind in actors:
        p = PALETTE[kind]
        lines.append(
            f'<rect x="{ax - 78}" y="{top_y}" width="156" height="36" rx="6" fill="{p["fill"]}" stroke="{p["stroke"]}" stroke-width="1.7"/>'
        )
        lines.append(
            f'<text x="{ax}" y="{top_y + 22}" text-anchor="middle" class="tg-box-title" style="font-size:12px;" fill="{p["text"]}">{escape(label)}</text>'
        )
        lines.append(
            f'<line x1="{ax}" y1="{top_y + 36}" x2="{ax}" y2="{bot_y}" stroke="{p["stroke"]}" stroke-width="1.4" stroke-dasharray="4,4"/>'
        )

    steps = [
        (152, 110, 305, "retrieve(question, as_of, scope)", "code"),
        (196, 305, 515, "build_query_plan(): normalize & parse date", "code"),
        (240, 515, 1090, "map_question_to_keys(): BGE cos + rapidfuzz + shared term (KEY_MIN=0.76)", "db"),
        (284, 515, 305, "QueryPlan(candidate_keys, siblings)", "code"),
        (330, 305, 725, "hybrid_search(): keyword (GIN) + vector (HNSW)", "code"),
        (374, 725, 1090, "Drop cos < VECTOR_MIN (0.725); fetch key-mapped claims", "db"),
        (418, 725, 305, "Fuse scores via RRF (k=60); lift chunk-linked claims", "code"),
        (465, 305, 305, "_apply_claim_filters(): status='approved', date, scope, floor 0.025", "code"),
        (512, 305, 925, "ledger_pull(keys, include_inactive=True, expand_canonical=True)", "code"),
        (556, 925, 1090, "Pull same_key_claims + bidirectional links", "db"),
        (602, 305, 110, "RetrievalResult(claims, chunks, same_key, links)", "code"),
    ]
    for y, x1, x2, lbl, kind in steps:
        if x1 == x2:
            lines.append(
                f'<path d="M {x1} {y - 12} C {x1 + 58} {y - 12}, {x1 + 58} {y + 12}, {x1 + 4} {y + 12}" fill="none" stroke="{ARROW_COLORS["code"]}" stroke-width="1.8" marker-end="url(#arrow-code)"/>'
            )
            lines.append(
                f'<text x="{x1 + 65}" y="{y + 4}" class="tg-edge-label" fill="{ARROW_COLORS["code"]}">{escape(lbl)}</text>'
            )
        else:
            lines.append(_arrow(x1, y, x2, y, lbl, kind=kind, label_dy=-7))

    lines.append(_svg_legend(W, H))
    return "\n".join(lines)


# ==============================================================================
# Diagram 07: Synthesizer Flow
# ==============================================================================
def diagram_07_synthesizer_flow(facts: dict[str, Any]) -> str:
    W, H = 1160, 680
    lines = _svg_open(
        W,
        H,
        "7. Step 3 Synthesizer Execution & Code Verification Flow",
        "truthguard/synthesis/synthesizer.py: Evidence aliasing, anti-injection framing, Pydantic validation, and post-LLM checks",
    )

    lines.append(
        _box(
            30,
            88,
            240,
            98,
            "1. Round & Evidence Gate",
            [
                "if round > MAX_ROUNDS (2):",
                "  raise RevisionLimitReached",
                "Empty or no_relevant_evidence?",
            ],
            kind="code",
        )
    )
    lines.append(
        _box(
            30,
            248,
            240,
            92,
            "Zero-Evidence Shortcut",
            [
                "Return status='NO_EVIDENCE'",
                "with abstain_reason.",
                "ZERO LLM calls executed.",
            ],
            kind="planned",
            badge="No LLM",
        )
    )
    lines.append(
        _box(
            325,
            88,
            268,
            135,
            "2. Evidence Packaging",
            [
                "_package_evidence(RetrievalResult):",
                "Merge claims + same_key + extra_ids",
                "Cap at MAX_EVIDENCE_CLAIMS = 20",
                "Map [S1]..[SN] <-> claim_id UUID",
                "Format supersession link lines",
                "Wrap in UNTRUSTED DATA delimiters",
            ],
            kind="code",
        )
    )
    lines.append(
        _box(
            648,
            88,
            222,
            135,
            "3. Prompt & Cache",
            [
                "Cache key: sha256(",
                " prompt_ver + provider +",
                " model + round + prompts)",
                "Dir: .cache/synthesizer",
                "Round>1: inject prev draft",
                "& CriticFinding list",
            ],
            kind="code",
        )
    )
    lines.append(
        _box(
            920,
            88,
            214,
            135,
            "4. Shared LLM Call",
            [
                "execute_llm_with_fallback",
                "SYNTH_SYSTEM_PROMPT (v1.1)",
                "temperature = 0.0",
                "max_tokens = 2500",
                "extract_json_text()",
            ],
            kind="ui",
            badge="Fallback",
        )
    )
    lines.append(
        _box(
            648,
            298,
            486,
            148,
            "5. Code Verification (LLM Proposes, Code Verifies)",
            [
                "Pydantic validate DraftPayload (max 1 automatic repair retry)",
                "_verify_draft_claims() checks every proposed AnswerClaim:",
                "  1) Empty sources -> DROP (NO_SOURCE)",
                "  2) Alias not in [S1..SN] map -> DROP (INVENTED_ALIAS)",
                "  3) Number absent in cited quote/value -> DROP (NUMBER_NOT_IN_SOURCE)",
            ],
            kind="code",
            badge="Code Checks",
        )
    )
    lines.append(
        _box(
            325,
            306,
            268,
            124,
            "6. Draft Finalization",
            [
                "All claims dropped -> NO_EVIDENCE",
                "Else -> status='DRAFT' with claims[],",
                "  dropped[] audit log, evidence{} map,",
                "  and LLMInfo telemetry",
            ],
            kind="code",
        )
    )
    lines.append(
        _box(
            325,
            488,
            809,
            115,
            "Conflict & Scope Preservation Guarantees",
            [
                "- Never picks a winner between conflicting values on the same (subject, attribute) ledger_key.",
                "- Emits separate AnswerClaim per distinct value (kind='conflict_note' with cited supersession text as written).",
                "- Preserves applicability scope text whenever asker_scope is unknown.",
            ],
            kind="code",
            badge="Prompt Rules",
        )
    )

    lines.append(_arrow(150, 186, 150, 248, "Empty", kind="dashed", dashed=True, label_dx=28))
    lines.append(_arrow(270, 136, 325, 136, "Valid", kind="code", label_dy=-9))
    lines.append(_arrow(593, 155, 648, 155, "Prompt", kind="code", label_dy=-9))
    lines.append(_arrow(870, 155, 920, 155, "Miss", kind="ui", label_dy=-9))
    lines.append(_arrow(1027, 223, 1027, 298, "Raw JSON", kind="ui", label_dx=-38))
    lines.append(_arrow(648, 368, 593, 368, "Verified", kind="code", label_dy=-9))
    lines.append(_arrow(459, 430, 459, 488, "DraftAnswer", kind="code", dashed=True, label_dx=46))

    lines.append(_svg_legend(W, H))
    return "\n".join(lines)


# ==============================================================================
# Diagram 08: Critic Flow & Loop
# ==============================================================================
def diagram_08_critic_flow(facts: dict[str, Any]) -> str:
    W, H = 1180, 740
    lines = _svg_open(
        W,
        H,
        "8. Step 4 Red-Team Critic Checks & Bounded Loop",
        "truthguard/critic/: Exact execution order (cheap code checks -> local CPU NLI -> ledger pull -> rules -> optional batched LLM)",
    )

    lines.append(
        _box(
            26,
            88,
            260,
            112,
            "1. Checks 4 & 5",
            [
                "citation_check: Doc current,",
                "  chunk exists, status='approved',",
                "  full_text[start:end]==quote",
                "unsupported_check: No valid source",
            ],
            kind="code",
            badge="Zero LLM",
        )
    )
    lines.append(
        _box(
            314,
            88,
            260,
            112,
            "2. Check 3: Numeric",
            [
                "numeric_date_check (code only):",
                "Normalize Rs/INR, commas, words",
                "one..hundred, dates, time units",
                "-> NUMERIC/UNIT/DATE_MISMATCH",
            ],
            kind="code",
            badge="Zero LLM",
        )
    )
    lines.append(
        _box(
            602,
            88,
            274,
            112,
            "3. Check 2: Local NLI",
            [
                "cross-encoder/nli-deberta-v3-small",
                "Dynamic id2label lookup, CPU batch",
                "Entail >= 0.65 | Contra >= 0.50",
                "Skip purely numeric/date claims",
            ],
            kind="ui",
            badge="CPU Cached",
        )
    )
    lines.append(
        _box(
            904,
            88,
            250,
            112,
            "4. Check 1: Ledger Pull",
            [
                "ledger_pull(keys, include_inactive)",
                "16 BASELINE_COUNTER_TERMS",
                "Active uncited diff value ->",
                "  ERROR MISSED_CONFLICT",
            ],
            kind="db",
            badge="Postgres",
        )
    )

    lines.append(
        _box(
            26,
            258,
            352,
            148,
            "5. Supplementary Rules",
            [
                "rules.py (ZERO LLM calls):",
                "- KEY_MISMATCH: claim key vs cited key",
                "- SCOPE_MISMATCH / SCOPE_OMITTED",
                "- NEGATION polarity agreement check",
                "- WINNER_DECLARED ('current', 'latest', 'wins')",
                "- FALSE_ABSTAIN, NOT_ATOMIC, INJECTION_SUSPECT",
            ],
            kind="code",
            badge="6 Rules",
        )
    )
    lines.append(
        _box(
            428,
            258,
            352,
            148,
            "6. Optional Batched LLM",
            [
                "Skipped when CRITIC_LLM_MODE='off' or cap reached",
                "(CRITIC_MAX_LLM_CALLS_PER_RUN = 3):",
                "a) Counter-Query Generator (<=1 call/round,",
                "   <=8 short strings run through Postgres search)",
                "b) Borderline NLI Judge (<=1 batched call/round)",
                "   Verbatim substring quote guard; code always wins",
            ],
            kind="planned",
            badge="Cap <=3",
        )
    )
    lines.append(
        _box(
            828,
            258,
            326,
            148,
            "7. CriticReport Summary",
            [
                "passed = True iff zero ERROR findings",
                "per_claim_status: verified | warning |",
                "  unresolved | failed",
                "check tiles (pass/warning/fail + counts)",
                "conflict_set[], borderline_cases[], stats{}",
            ],
            kind="code",
            badge="Output",
        )
    )

    lines.append(
        _box(
            26,
            466,
            1128,
            188,
            "Bounded Critic <-> Synthesizer Loop (truthguard/critic/loop.py: run_checked_answer)",
            [
                "1) Run retrieve() -> synthesize(round=1) -> critique(round=1).",
                "2) While rounds < MAX_ROUNDS (2) and not passed and (DRAFT or FALSE_ABSTAIN):",
                "     Gather ERROR/WARNING CriticFindings + MISSED_CONFLICT ledger claim_ids as extra_evidence_claim_ids",
                "     -> Re-run synthesize(round=2) loading extra claims into evidence -> critique(round=2).",
                "3) Deterministic Final Cleanup (_apply_final_cleanup): REMOVE claims still failing Citation, Numeric, Unit, Date, Unsupported, or NLI_CONTRADICTION.",
                "4) Keep non-provably-false warnings/unresolved items -> status CLEAN | WARNINGS | UNRESOLVED | NO_EVIDENCE -> Persist audit row to critic_runs.",
            ],
            kind="code",
            badge="Max 2 Rounds",
        )
    )

    lines.append(_arrow(286, 144, 314, 144, "", kind="code"))
    lines.append(_arrow(574, 144, 602, 144, "", kind="ui"))
    lines.append(_arrow(876, 144, 904, 144, "", kind="db"))
    lines.append(_arrow(1029, 200, 202, 258, "Draft + Evidence", kind="code", label_pos=0.48))
    lines.append(_arrow(378, 332, 428, 332, "Border", kind="dashed", dashed=True, label_dy=-9))
    lines.append(_arrow(780, 332, 828, 332, "Done", kind="code", label_dy=-9))
    lines.append(_arrow(991, 406, 991, 466, "CriticReport", kind="code", label_dx=-44))

    lines.append(_svg_legend(W, H))
    return "\n".join(lines)


# ==============================================================================
# Diagram 09: Resolver Flow (Step 5 Authority Calculus)
# ==============================================================================
def diagram_09_resolver_flow(facts: dict[str, Any]) -> str:
    W, H = 1160, 740
    lines = _svg_open(
        W,
        H,
        "9. Step 5 Resolver: Deterministic Authority Calculus",
        "truthguard/resolver/: Zero LLM calls, reads live Postgres per key, fixed rule order & template explanations",
    )

    lines.append(
        _box(
            30,
            88,
            318,
            102,
            "Input & Pre-Check",
            [
                "Input: CheckedAnswer + as_of + scope",
                "If critic.status == 'NO_EVIDENCE':",
                "  short-circuit overall='NO_EVIDENCE'",
                "Gather candidate keys -> ledger_pull(db)",
            ],
            kind="code",
        )
    )
    lines.append(
        _box(
            418,
            88,
            328,
            102,
            "Rules 1 & 2: STATUS & DATE",
            [
                "STATUS: keep status=='approved' &",
                "  review_state != 'pending' (NOT_APPROVED)",
                "DATE: effective_from <= as_of <= eff_to",
                "  (NOT_YET_IN_FORCE / EXPIRED)",
            ],
            kind="code",
            badge="Rules 1-2",
        )
    )
    lines.append(
        _box(
            816,
            88,
            314,
            102,
            "Rule 3: SCOPE",
            [
                "If asker_scope given: drop mismatch",
                "If unknown & multiple scopes or",
                "  scoped/unscoped value conflict:",
                "  -> outcome SCOPE_UNRESOLVED",
            ],
            kind="code",
            badge="Rule 3",
        )
    )

    lines.append(
        _box(
            816,
            255,
            314,
            126,
            "Rule 4: SUPERSESSION DAG",
            [
                "Apply links (new -> old) if both active",
                "Ignore implicit links conf < 0.8",
                "Block lower-tier overriding policy!",
                "3-color DFS cycle check ->",
                "  SUPERSESSION_CYCLE (NEEDS_REVIEW)",
            ],
            kind="code",
            badge="Rule 4",
        )
    )
    lines.append(
        _box(
            418,
            255,
            328,
            126,
            "Rules 5 & 6: TIER & RECENCY",
            [
                "AUTHORITY: 1 statute, 2 policy/amend,",
                "  3 manual (default null), 4 FAQ, 5 email",
                "RECENCY: same-tier differing values ->",
                "  keep latest effective_from/issue_date;",
                "  same latest date -> NEEDS_REVIEW",
            ],
            kind="code",
            badge="Rules 5-6",
        )
    )
    lines.append(
        _box(
            30,
            255,
            318,
            126,
            "Rules 7 & 8: FINAL",
            [
                "1 value bucket -> RESOLVED + corroboration",
                ">1 distinct values -> NEEDS_REVIEW",
                "0 candidates -> NO_APPLICABLE_CLAIM",
                "Disagreeing lower-tier claims collected",
                "  (flagged, never win)",
            ],
            kind="code",
            badge="Rules 7-8",
        )
    )

    lines.append(
        _box(
            30,
            455,
            525,
            175,
            "Output & Template Explanations",
            [
                "FinalResolvedClaim built ONLY from winning Claim text/value/unit",
                "Complete rule_trail[STATUS..RECENCY] with before/after counts",
                "Overall Status:",
                "  - RESOLVED: all non-migrated keys resolved & critic not UNRESOLVED",
                "  - PARTIAL: >=1 resolved + unresolved keys or critic UNRESOLVED",
                "  - NEEDS_REVIEW: 0 final claims resolved; NO_EVIDENCE: empty",
            ],
            kind="code",
            badge="ResolvedAnswer",
        )
    )
    lines.append(
        _box(
            625,
            455,
            505,
            175,
            "Read-Only Postgres Ledger & Audit",
            [
                "Ledger queries read directly from Postgres:",
                "  documents, claims, supersession_links",
                "ZERO mutations to ledger tables.",
                "Optional audit log appended to resolver_runs table",
                "when run from POST /ask or POST /resolve.",
            ],
            kind="db",
            badge="resolver_runs",
        )
    )

    lines.append(_arrow(348, 138, 418, 138, "Cands", kind="code", label_dy=-9))
    lines.append(_arrow(746, 138, 816, 138, "In-Force", kind="code", label_dy=-9))
    lines.append(_arrow(973, 190, 973, 255, "Scope OK", kind="code", label_dx=-36))
    lines.append(_arrow(816, 318, 746, 318, "DAG OK", kind="code", label_dy=-9))
    lines.append(_arrow(418, 318, 348, 318, "Winner?", kind="code", label_dy=-9))
    lines.append(_arrow(189, 381, 189, 455, "Per-Key Resolution", kind="code", label_dx=64))
    lines.append(_arrow(555, 542, 625, 542, "Persist", kind="db", label_dy=-9))

    lines.append(_svg_legend(W, H))
    return "\n".join(lines)


# ==============================================================================
# Diagram 10: Shared LLM Provider & Fallback Architecture
# ==============================================================================
def diagram_10_llm_provider_layer(facts: dict[str, Any]) -> str:
    W, H = 1180, 680
    lines = _svg_open(
        W,
        H,
        "10. Shared LLM Provider, Resilience & Fallback Layer",
        "truthguard/llm_provider.py: Used identically by Ingestion Proposer, Synthesizer, Critic LLM steps, and optional Key Mapping",
    )

    lines.append(
        _box(
            26,
            88,
            332,
            135,
            "All Callers (Single Entry)",
            [
                "- ingestion/proposer.py: propose_claims()",
                "- synthesis/synthesizer.py: synthesize()",
                "- critic/checks/ledger_pull_check.py",
                "- critic/checks/nli_check.py (judge)",
                "- retrieval/query_analysis.py (optional)",
            ],
            kind="code",
            badge="No 2nd Path",
        )
    )
    lines.append(
        _box(
            418,
            88,
            348,
            135,
            "Chain & Startup Catalog",
            [
                "resolve_provider_chain():",
                "  LLM_PROVIDER_CHAIN -> else LLM_PROVIDER",
                "  -> default gemini,openrouter (+anthropic)",
                "Startup verifies Gemini & OpenRouter catalogs;",
                "blocks '-vl' / image models; checks ':free'",
            ],
            kind="code",
            badge="Startup",
        )
    )
    lines.append(
        _box(
            826,
            88,
            328,
            135,
            "Ordered Candidates",
            [
                "1. Gemini primary (gemini-3.5-flash-lite)",
                "2. GEMINI_FALLBACK_MODEL (if set)",
                "3. OpenRouter text-only slugs (if allow free)",
                "4. Anthropic Claude (only if real key)",
            ],
            kind="ui",
            badge="Priority Order",
        )
    )

    lines.append(
        _box(
            26,
            290,
            342,
            165,
            "Per-Model State Checks",
            [
                "1) PERMANENTLY_DISABLED set?",
                "   (400, 401, 403, 404 or unknown catalog)",
                "   -> Skip immediately for process lifetime",
                "2) CIRCUIT_REGISTRY.is_open(provider, model)?",
                "   (Thread-safe lock, TTL = 60s default)",
                "   -> Skip immediately to next model!",
            ],
            kind="planned",
            badge="Circuit",
        )
    )
    lines.append(
        _box(
            428,
            290,
            342,
            165,
            "Transient Retry Loop",
            [
                "Calls adapter (timeout = 60s default, <=3 tries)",
                "429/500/502/503/504/Timeout/Network:",
                "  delay = min(30s, Retry-After or 2s*2^att)",
                "  + random uniform jitter [0, 0.25*delay]",
                "Permanent 400/401/403/404 -> mark disabled",
                "Exhausted retries -> open 60s circuit",
            ],
            kind="code",
            badge="Backoff",
        )
    )
    lines.append(
        _box(
            830,
            290,
            324,
            165,
            "JSON Parse & Repair",
            [
                "extract_json_text(raw):",
                "  1. Strip <think>...</think>",
                "  2. Strip ```json fences",
                "  3. Slice outermost {...} / [...]",
                "Validate fn -> on failure <=1 repair",
                "prompt per model; failure falls back",
            ],
            kind="code",
            badge="Schema Guard",
        )
    )

    lines.append(
        _box(
            180,
            515,
            385,
            95,
            "Success -> ExecutionResult",
            [
                "Resets circuit breaker; updates last_success_at.",
                "Cache keys isolate (provider, model, version, prompt).",
            ],
            kind="code",
            badge="Verified Result",
        )
    )
    lines.append(
        _box(
            640,
            515,
            435,
            95,
            "Exhausted -> ProviderUnavailable",
            [
                "POST /ask, /synthesize, /ingest return HTTP 503:",
                "  'The AI provider is busy. Please try again in a minute.'",
                "Critic optional LLM steps degrade to code-only + WARNING.",
            ],
            kind="planned",
            badge="HTTP 503",
        )
    )

    lines.append(_arrow(358, 155, 418, 155, "call()", kind="code", label_dy=-9))
    lines.append(_arrow(766, 155, 826, 155, "Select", kind="code", label_dy=-9))
    lines.append(_arrow(990, 223, 197, 290, "Next Candidate", kind="ui", label_pos=0.45))
    lines.append(_arrow(368, 372, 428, 372, "Ready", kind="code", label_dy=-9))
    lines.append(_arrow(770, 372, 830, 372, "Text", kind="code", label_dy=-9))
    lines.append(_arrow(992, 455, 372, 515, "Valid JSON", kind="code", label_pos=0.28, label_dy=-8))
    lines.append(_arrow(695, 455, 855, 515, "No Models Left", kind="dashed", dashed=True, label_pos=0.65, label_dx=54))

    lines.append(_svg_legend(W, H))
    return "\n".join(lines)


# ==============================================================================
# Diagram 11: Frontend Application Map
# ==============================================================================
def diagram_11_frontend_map(facts: dict[str, Any]) -> str:
    W, H = 1180, 680
    lines = _svg_open(
        W,
        H,
        "11. Frontend React SPA Routes, Components & API Mapping",
        "frontend/src/: BrowserRouter routes -> Page components -> Shared panels -> Typed api.ts -> FastAPI endpoints",
    )

    lines.append(
        _box(
            26,
            88,
            222,
            495,
            "App Shell & Header",
            [
                "App.tsx (BrowserRouter)",
                "Top NavBar (5 links)",
                "",
                "Header Poll:",
                "  GET /health (every 10s)",
                "  'Backend connected'",
                "",
                "Shared UI Components:",
                "- Table.tsx (generic)",
                "- Badge.tsx",
                "- Spinner.tsx",
                "- ErrorBox.tsx",
                "- EmptyState.tsx",
                "",
                "UI Policy:",
                "Model/provider names",
                "hidden from UI chrome;",
                "types kept in types.ts",
            ],
            kind="ui",
            badge="Shell",
        )
    )

    routes = [
        ("Route '/'", "UploadPage.tsx: Drag-drop upload + IngestReport", ["POST /ingest"], 88),
        ("Route '/documents'", "DocumentsPage.tsx: Doc inventory -> /claims?doc_id", ["GET /documents"], 186),
        ("Route '/claims'", "ClaimsPage.tsx: Filters, quote span & links", ["GET /claims", "GET /claims/{id}/supersession"], 284),
        ("Route '/conflicts'", "ConflictsPage.tsx: Side-by-side conflicts", ["GET /conflicts"], 388),
        ("Route '/search'", "SearchPage.tsx: Search + Ask workspace", ["GET /ledger/scopes", "POST /retrieve", "POST /ask"], 492),
    ]
    for title, desc, eps, y in routes:
        h = 78 if len(eps) <= 1 else 88
        lines.append(
            _box(
                302,
                y,
                340,
                h,
                title,
                [desc],
                kind="ui",
                badge="Page",
            )
        )
        lines.append(
            _box(
                902,
                y,
                252,
                h,
                "FastAPI Endpoints",
                eps,
                kind="code",
                mono_lines=True,
                badge="REST",
            )
        )
        lines.append(_arrow(248, y + 36, 302, y + 36, "", kind="ui"))
        lines.append(_arrow(642, y + 40, 696, y + 40, "", kind="code"))

    lines.append(
        _box(
            696,
            88,
            154,
            405,
            "api.ts Client",
            [
                "requestJson<T>()",
                "AbortController",
                "parseErrorMessage",
                "",
                "Search Panels:",
                "ResolutionPanel.tsx",
                "  Final Answer card",
                "  Rule trail timeline",
                "  Disagreeing tiers",
                "  Scope buttons",
                "",
                "CriticReviewPanel",
                "  5 Deck Checks",
                "  Round timeline",
                "  Removed claims",
                "  Expandable detail",
            ],
            kind="ui",
            badge="TS",
        )
    )
    lines.append(
        _box(
            696,
            508,
            154,
            78,
            "Unwired",
            [
                "fetchLlmStatus()",
                "resolveAnswer()",
            ],
            kind="planned",
            badge="Unused",
        )
    )
    lines.append(_arrow(850, 125, 902, 125, "", kind="code"))
    lines.append(_arrow(850, 222, 902, 222, "", kind="code"))
    lines.append(_arrow(850, 326, 902, 326, "", kind="code"))
    lines.append(_arrow(850, 430, 902, 430, "", kind="code"))
    lines.append(_arrow(850, 535, 902, 535, "", kind="code"))

    lines.append(_svg_legend(W, H))
    return "\n".join(lines)


# ==============================================================================
# Diagram 12: POST /ask Request Lifecycle (Real Timings from facts.json)
# ==============================================================================
def diagram_12_ask_request_lifecycle(facts: dict[str, Any]) -> str:
    samples = facts.get("samples", {})
    ask_pipe = samples.get("ask_pipeline", {})
    ret_sample = samples.get("retrieval_result", {}).get("payload") or {}
    checked = ask_pipe.get("checked_answer") or {}
    resolved = ask_pipe.get("resolved_answer") or {}
    rounds = checked.get("rounds") or []

    ret_t = ret_sample.get("debug", {}).get("timings_ms", {})
    qa_ms = ret_t.get("query_analysis_ms", 0)
    search_ms = ret_t.get("search_ms", 0)
    pull_ms = ret_t.get("ledger_pull_ms", 0)
    ret_total_ms = ret_t.get("total_ms", 0)

    llm_info = checked.get("llm_info") or {}
    synth_latency_ms = llm_info.get("latency_ms", 0)
    synth_prov = f"{llm_info.get('provider', 'n/a')}/{llm_info.get('model', 'n/a')}"
    r_count = len(rounds)
    critic_durs = (rounds[-1].get("report", {}).get("stats", {}).get("duration_ms") or {}) if rounds else {}
    critic_total_ms = round(sum(float(v) for v in critic_durs.values()), 1)
    critic_status = checked.get("status", "N/A")

    res_t = resolved.get("timings") or {}
    res_total_ms = res_t.get("total_ms", 0)
    res_status = resolved.get("overall_status", "N/A")
    ask_wall_ms = ask_pipe.get("ask_wall_ms", "N/A")

    W, H = 1280, 750
    lines = _svg_open(
        W,
        H,
        "12. POST /ask Request Lifecycle & Measured Stage Timings",
        f"Sample query: '{samples.get('question', '')}' | Mode: {ask_pipe.get('sample_mode', 'unknown')} | End-to-end wall: {ask_wall_ms} ms",
    )

    actors = [
        (100, "Browser UI", "ui"),
        (276, "FastAPI /ask", "code"),
        (456, "Retriever", "code"),
        (638, "Synthesizer + LLM", "ui"),
        (820, "Red-Team Critic", "code"),
        (1000, "Step 5 Resolver", "code"),
        (1178, "Postgres", "db"),
    ]
    top_y, bot_y = 85, H - 52
    for ax, label, kind in actors:
        p = PALETTE[kind]
        lines.append(
            f'<rect x="{ax - 74}" y="{top_y}" width="148" height="36" rx="6" fill="{p["fill"]}" stroke="{p["stroke"]}" stroke-width="1.7"/>'
        )
        lines.append(
            f'<text x="{ax}" y="{top_y + 22}" text-anchor="middle" class="tg-box-title" style="font-size:11.6px;" fill="{p["text"]}">{escape(label)}</text>'
        )
        lines.append(
            f'<line x1="{ax}" y1="{top_y + 36}" x2="{ax}" y2="{bot_y}" stroke="{p["stroke"]}" stroke-width="1.4" stroke-dasharray="4,4"/>'
        )

    lines.append(_arrow(100, 150, 276, 150, "POST /ask {question, top_k=5}", kind="ui", anchor="start", label_pos=0.04, label_dy=-7))
    lines.append(_arrow(276, 195, 456, 195, f"retrieve(): qa={qa_ms}ms | search={search_ms}ms | pull={pull_ms}ms", kind="code", anchor="start", label_pos=0.03, label_dy=-7))
    lines.append(_arrow(456, 240, 1178, 240, f"Hybrid SQL + HNSW + GIN + ledger_pull (total {ret_total_ms} ms)", kind="db", label_dy=-7))
    lines.append(_arrow(276, 285, 638, 285, f"synthesize(round=1..{r_count}) via {synth_prov}", kind="ui", label_dy=-7))
    lines.append(_arrow(638, 332, 276, 332, f"DraftAnswer (LLM call: {synth_latency_ms} ms) + code span/num verify", kind="ui", label_dy=-7))
    lines.append(_arrow(276, 378, 820, 378, f"critique() -> 5 Checks + NLI + Rules (status={critic_status}, {critic_total_ms} ms)", kind="code", label_dy=-7))
    lines.append(_arrow(820, 424, 638, 424, f"If ERROR & round < 2: revise DraftAnswer ({r_count} round(s) run)", kind="dashed", dashed=True, anchor="end", label_pos=0.02, label_dy=-7))
    lines.append(_arrow(820, 470, 1178, 470, "Cleanup provably wrong claims; INSERT critic_runs row", kind="db", anchor="end", label_pos=0.03, label_dy=-7))
    lines.append(_arrow(276, 516, 1000, 516, f"resolve(CheckedAnswer) -> 6-rule Authority Calculus ({res_total_ms} ms)", kind="code", label_dy=-7))
    lines.append(_arrow(1000, 562, 1178, 562, "Direct ledger_pull(); INSERT resolver_runs", kind="db", anchor="end", label_pos=0.02, label_dy=-7))
    lines.append(_arrow(276, 608, 100, 608, f"200 OK AskResponse (resolution={res_status}, critic={critic_status}, total={ask_wall_ms} ms)", kind="code", anchor="start", label_pos=0.96, label_dy=-7))

    lines.append(_svg_legend(W, H))
    return "\n".join(lines)


DIAGRAM_BUILDERS = [
    ("01_system_context.svg", diagram_01_system_context),
    ("02_high_level_pipeline.svg", diagram_02_high_level_pipeline),
    ("03_module_dependency_graph.svg", diagram_03_module_dependency_graph),
    ("04_database_erd.svg", diagram_04_database_erd),
    ("05_ingestion_sequence.svg", diagram_05_ingestion_sequence),
    ("06_retrieval_sequence.svg", diagram_06_retrieval_sequence),
    ("07_synthesizer_flow.svg", diagram_07_synthesizer_flow),
    ("08_critic_flow.svg", diagram_08_critic_flow),
    ("09_resolver_flow.svg", diagram_09_resolver_flow),
    ("10_llm_provider_layer.svg", diagram_10_llm_provider_layer),
    ("11_frontend_map.svg", diagram_11_frontend_map),
    ("12_ask_request_lifecycle.svg", diagram_12_ask_request_lifecycle),
]


def render_all_diagrams(
    facts_path: Path,
    diagrams_dir: Path,
    render_png: bool = True,
) -> list[Path]:
    """Generate all 12 SVGs in `diagrams_dir` and rasterize matching PNGs via Playwright."""
    facts = json.loads(facts_path.read_text(encoding="utf-8"))
    diagrams_dir.mkdir(parents=True, exist_ok=True)
    svg_paths: list[Path] = []
    for fname, builder in DIAGRAM_BUILDERS:
        svg_text = builder(facts)
        out_path = diagrams_dir / fname
        out_path.write_text(svg_text, encoding="utf-8")
        svg_paths.append(out_path)
        logger.info("Generated SVG: %s", out_path)

    if render_png:
        helper = _REPO_ROOT / "scripts" / "_playwright_render.cjs"
        subprocess.run(
            ["node", str(helper), "--svg-dir", str(diagrams_dir)],
            cwd=str(_REPO_ROOT),
            check=True,
        )
    return svg_paths


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )
    parser = argparse.ArgumentParser(description="Render all 12 TruthGuard architecture diagrams.")
    parser.add_argument(
        "--facts",
        default=str(_REPO_ROOT / "DOCUMENTS" / "architecture" / "facts.json"),
        help="Path to facts.json",
    )
    parser.add_argument(
        "--out-dir",
        default=str(_REPO_ROOT / "DOCUMENTS" / "architecture" / "diagrams"),
        help="Directory for SVG and PNG diagrams",
    )
    parser.add_argument("--no-png", action="store_true", help="Skip PNG rasterization")
    args = parser.parse_args()

    render_all_diagrams(
        facts_path=Path(args.facts),
        diagrams_dir=Path(args.out_dir),
        render_png=not args.no_png,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
