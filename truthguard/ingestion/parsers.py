"""Document parsers for PDF, DOCX, and TXT files with deterministic normalization."""

from __future__ import annotations

import hashlib
import logging
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import docx
import fitz  # PyMuPDF

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ParsedDoc:
    """Normalized document text with page character ranges and SHA-256 content hash."""

    text: str
    page_map: list[tuple[int, int, int]]
    content_hash: str


def normalize_text(raw: str) -> str:
    """Normalize text once: Unicode NFC, strip trailing spaces per line, collapse 3+ newlines to 2."""
    text = unicodedata.normalize("NFC", raw)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [line.rstrip() for line in text.split("\n")]
    text = "\n".join(lines)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _sha256(text: str) -> str:
    """Return the hex SHA-256 digest of UTF-8 encoded text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def page_for_offset(page_map: list[tuple[int, int, int]], offset: int) -> int:
    """Return the 1-based page number containing `offset`."""
    if not page_map:
        return 1
    for start, end, page_no in page_map:
        if start <= offset < end:
            return page_no
    if offset < page_map[0][0]:
        return page_map[0][2]
    return page_map[-1][2]


def parse_pdf(path: str | Path) -> ParsedDoc:
    """Parse a PDF file using PyMuPDF, joining pages with '\\n\\n' and recording page offsets."""
    file_path = Path(path)
    doc = fitz.open(str(file_path))
    try:
        raw_pages: list[tuple[int, str]] = []
        for idx, page in enumerate(doc, start=1):
            page_text = normalize_text(page.get_text("text"))
            raw_pages.append((idx, page_text))
    finally:
        doc.close()

    parts: list[str] = []
    page_map: list[tuple[int, int, int]] = []
    cursor = 0
    for page_no, page_text in raw_pages:
        if not page_text:
            page_map.append((cursor, cursor, page_no))
            continue
        if parts:
            parts.append("\n\n")
            cursor += 2
        start = cursor
        parts.append(page_text)
        cursor += len(page_text)
        page_map.append((start, cursor, page_no))

    full_text = "".join(parts)
    return ParsedDoc(text=full_text, page_map=page_map, content_hash=_sha256(full_text))


def parse_docx(path: str | Path) -> ParsedDoc:
    """Parse a DOCX file preserving paragraphs, headings on their own lines, and table rows."""
    file_path = Path(path)
    document = docx.Document(str(file_path))

    blocks: list[str] = []
    # Iterate body elements in document order so paragraphs and tables keep reading order
    para_map = {p._element: p for p in document.paragraphs}
    table_map = {t._element: t for t in document.tables}

    for child in document.element.body:
        if child in para_map:
            text = para_map[child].text.strip()
            if text:
                blocks.append(text)
        elif child in table_map:
            table = table_map[child]
            for row in table.rows:
                cells = [cell.text.strip().replace("\n", " ") for cell in row.cells]
                row_text = " | ".join(c for c in cells if c)
                if row_text:
                    blocks.append(row_text)

    normalized = normalize_text("\n\n".join(blocks))
    page_map = [(0, len(normalized), 1)]
    return ParsedDoc(
        text=normalized, page_map=page_map, content_hash=_sha256(normalized)
    )


def parse_txt(path: str | Path) -> ParsedDoc:
    """Parse a plain UTF-8 text file and normalize once."""
    file_path = Path(path)
    raw = file_path.read_text(encoding="utf-8-sig")
    normalized = normalize_text(raw)
    page_map = [(0, len(normalized), 1)]
    return ParsedDoc(
        text=normalized, page_map=page_map, content_hash=_sha256(normalized)
    )


def parse_document(path: str | Path) -> ParsedDoc:
    """Dispatch document parsing by file extension (.pdf, .docx, .txt)."""
    file_path = Path(path)
    ext = file_path.suffix.lower()
    if ext == ".pdf":
        return parse_pdf(file_path)
    if ext == ".docx":
        return parse_docx(file_path)
    if ext in {".txt", ".md"}:
        return parse_txt(file_path)
    raise ValueError(f"Unsupported document extension: {ext!r} for {file_path}")
