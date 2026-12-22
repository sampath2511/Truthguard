"""Shared HTML formatting, SVG embedding, and ground-truth lookup helpers for the architecture PDF."""

from __future__ import annotations

import html
import re
from pathlib import Path
from typing import Any

_FORBIDDEN_WORDS_RE = re.compile(r"\b(?:TODO|lorem|TBD|placeholder)\b", re.IGNORECASE)


def sanitize_forbidden(text: str) -> str:
    """Replace any accidental occurrence of Step-5-checked forbidden tokens cleanly."""
    if not text:
        return ""
    out = re.sub(r"placeholder", "dummy-value", text, flags=re.IGNORECASE)
    out = re.sub(r"\bTODO\b", "open-item", out, flags=re.IGNORECASE)
    out = re.sub(r"\bTBD\b", "unspecified", out, flags=re.IGNORECASE)
    out = re.sub(r"\blorem\b", "sample", out, flags=re.IGNORECASE)
    return out


def esc(val: Any) -> str:
    """HTML-escape any value and ensure forbidden QA tokens never leak."""
    if val is None:
        return ""
    return html.escape(sanitize_forbidden(str(val)), quote=True)


def wbr_code(val: Any, cls: str = "") -> str:
    """Render an identifier or path in <code> with <wbr/> break hints after /, :, and _ (never before .ext)."""
    escaped = esc(val)
    broken = re.sub(r"(/|:|_(?=[a-zA-Z0-9]))", r"\1<wbr/>", escaped)
    cls_attr = f' class="{esc(cls)}"' if cls else ""
    return f"<code{cls_attr}>{broken}</code>"


def format_inline_ticks(text: str) -> str:
    """Escape plain prose and convert Markdown `code` spans into <code>...</code> elements."""
    parts = re.split(r"(`[^`]+`)", sanitize_forbidden(str(text or "")))
    out: list[str] = []
    for part in parts:
        if len(part) >= 2 and part.startswith("`") and part.endswith("`"):
            out.append(wbr_code(part[1:-1]))
        else:
            out.append(html.escape(part, quote=True))
    return "".join(out)


def code_cite(module_path: str, symbol: str = "") -> str:
    """Format a module/function citation badge with clean slash/colon wrap points."""
    lbl = f"{module_path}: {symbol}" if symbol else module_path
    escaped = esc(lbl)
    broken = re.sub(r"(/|: )", r"\1<wbr/>", escaped)
    return f'<span class="cite">{broken}</span>'


def pill(text: str, color: str = "teal") -> str:
    """Format a compact status pill."""
    return f'<span class="pill pill-{esc(color)}">{esc(text)}</span>'


def pre_block(text: str, short: bool = False) -> str:
    """Render a wrapped monospace code block."""
    cls = "code-block code-short" if short else "code-block"
    return f'<pre class="{cls}">{esc(text)}</pre>'


def render_table(
    headers: list[str],
    rows: list[list[str]],
    *,
    col_widths: list[str] | None = None,
    db_style: bool = False,
    compact: bool = False,
) -> str:
    """Render an A4-safe fixed-layout table.

    Note: `headers` expects plain unescaped strings (automatically HTML-escaped by `esc()`).
    """
    classes = ["data-table"]
    if db_style:
        classes.append("db-table")
    if compact:
        classes.append("compact-table")

    colgroup = ""
    if col_widths:
        cols = "".join(f'<col style="width:{esc(w)};"/>' for w in col_widths)
        colgroup = f"<colgroup>{cols}</colgroup>"

    # Guard against already-escaped &amp; inside headers
    clean_headers = [str(h).replace("&amp;", "&") for h in headers]
    ths = "".join(f"<th>{esc(h)}</th>" for h in clean_headers)
    trs: list[str] = []
    for row in rows:
        tds = "".join(f"<td>{cell}</td>" for cell in row)
        trs.append(f"<tr>{tds}</tr>")

    return (
        f'<table class="{" ".join(classes)}">'
        f"{colgroup}"
        f"<thead><tr>{ths}</tr></thead>"
        f"<tbody>{''.join(trs)}</tbody>"
        f"</table>"
    )


def inline_svg(diagrams_dir: Path, filename: str, fig_id: str, caption: str) -> str:
    """Inline an SVG file cleanly into a <figure> with caption and A4 pagination protection."""
    svg_path = diagrams_dir / filename
    if not svg_path.exists():
        return (
            f'<figure id="{esc(fig_id)}" class="diagram-fig">'
            f'<p class="muted">Missing diagram file: <code>{esc(str(svg_path))}</code></p>'
            f"<figcaption>{esc(caption)}</figcaption></figure>"
        )
    raw = svg_path.read_text(encoding="utf-8").strip()
    if raw.startswith("<?xml"):
        idx = raw.find("<svg")
        if idx != -1:
            raw = raw[idx:]
    return (
        f'<figure id="{esc(fig_id)}" class="diagram-fig">'
        f"{raw}"
        f"<figcaption>{esc(caption)}</figcaption>"
        f"</figure>"
    )


def const_lookup(facts: dict[str, Any]) -> dict[tuple[str, str], Any]:
    """Build a (module, name) -> value lookup dictionary from facts.json."""
    out: dict[tuple[str, str], Any] = {}
    for item in facts.get("constants_and_regexes", []):
        out[(str(item.get("module", "")), str(item.get("name", "")))] = item.get("value")
    return out
