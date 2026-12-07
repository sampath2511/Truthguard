"""Structure-aware document chunker with exact character-offset invariants."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

TARGET_MIN_CHARS = 300
TARGET_MAX_CHARS = 900

# Structural heading / clause start patterns
_HEADING_RE = re.compile(
    r"^(?:"
    r"(?:Article|Section|Clause|Part|Chapter)\s+[A-Za-z0-9IVXLC.\-]+"
    r"|(?:\d+(?:\.\d+)*[.)]|\([a-zA-Z0-9]+\))\s+\S+"
    r"|[A-Z][A-Z0-9\s\-:,/()]{4,}$"
    r")"
)

_TITLE_CASE_HEADING_RE = re.compile(
    r"^(?:[A-Z][a-zA-Z0-9'\-]+\s+){1,7}[A-Z][a-zA-Z0-9'\-]+:?$"
)

# Sentence boundary: punctuation followed by whitespace and a likely sentence start
_SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")


@dataclass(frozen=True)
class Chunk:
    """A contiguous slice of the normalized document text."""

    text: str
    start_char: int
    end_char: int
    section_title: Optional[str] = None


def _is_heading(line: str) -> bool:
    """Return True if a single line looks like a structural heading or clause header."""
    stripped = line.strip()
    if not stripped or len(stripped) > 120:
        return False
    if _HEADING_RE.match(stripped):
        return True
    if _TITLE_CASE_HEADING_RE.match(stripped) and not stripped.endswith("."):
        return True
    return False


def _trim_span(text: str, start: int, end: int) -> tuple[int, int] | None:
    """Trim leading and trailing whitespace from a [start, end) span."""
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    if start >= end:
        return None
    return start, end


def _split_into_blocks(text: str) -> list[tuple[int, int, Optional[str]]]:
    """Split text into structural spans (start, end, section_title) without modifying text."""
    blocks: list[tuple[int, int, Optional[str]]] = []
    n = len(text)
    if n == 0:
        return blocks

    # Find line boundaries with their exact offsets
    lines: list[tuple[int, int, str]] = []
    pos = 0
    for raw_line in text.split("\n"):
        line_end = pos + len(raw_line)
        lines.append((pos, line_end, raw_line))
        pos = line_end + 1  # +1 for '\n'

    current_section: Optional[str] = None
    block_start: Optional[int] = None
    block_end: Optional[int] = None
    block_section: Optional[str] = None

    def flush_block() -> None:
        nonlocal block_start, block_end, block_section
        if block_start is not None and block_end is not None:
            trimmed = _trim_span(text, block_start, block_end)
            if trimmed is not None:
                blocks.append((trimmed[0], trimmed[1], block_section))
        block_start = None
        block_end = None

    for line_start, line_end, line_str in lines:
        if not line_str.strip():
            flush_block()
            continue

        if _is_heading(line_str):
            flush_block()
            current_section = line_str.strip().rstrip(":")
            block_start = line_start
            block_end = line_end
            block_section = current_section
            # Keep heading attached if it's short, or let merge combine with following body
            continue

        if block_start is None:
            block_start = line_start
            block_end = line_end
            block_section = current_section
        else:
            block_end = line_end

    flush_block()
    return blocks


def _split_oversized_span(
    text: str,
    start: int,
    end: int,
    section_title: Optional[str],
    max_chars: int,
) -> list[tuple[int, int, Optional[str]]]:
    """Split an oversized span at sentence boundaries, never mid-sentence."""
    if end - start <= max_chars:
        return [(start, end, section_title)]

    slice_text = text[start:end]
    # Collect candidate split offsets relative to `start`
    split_points = [m.start() for m in _SENTENCE_BOUNDARY_RE.finditer(slice_text)]
    if not split_points:
        # No sentence boundary exists; keep whole rather than splitting mid-sentence
        return [(start, end, section_title)]

    result: list[tuple[int, int, Optional[str]]] = []
    cur_rel = 0
    last_good_rel = 0

    for sp in split_points:
        if sp - cur_rel <= max_chars:
            last_good_rel = sp
        else:
            if last_good_rel > cur_rel:
                trimmed = _trim_span(text, start + cur_rel, start + last_good_rel)
                if trimmed is not None:
                    result.append((trimmed[0], trimmed[1], section_title))
                cur_rel = last_good_rel
                # Advance cur_rel past whitespace
                while cur_rel < len(slice_text) and slice_text[cur_rel].isspace():
                    cur_rel += 1
                last_good_rel = sp if sp > cur_rel else cur_rel
            else:
                # Single sentence exceeds max_chars; cut at first sentence boundary after it
                trimmed = _trim_span(text, start + cur_rel, start + sp)
                if trimmed is not None:
                    result.append((trimmed[0], trimmed[1], section_title))
                cur_rel = sp
                while cur_rel < len(slice_text) and slice_text[cur_rel].isspace():
                    cur_rel += 1
                last_good_rel = cur_rel

    if cur_rel < len(slice_text):
        # Check if remaining tail still exceeds max_chars and has a last_good_rel
        if len(slice_text) - cur_rel > max_chars and last_good_rel > cur_rel:
            trimmed = _trim_span(text, start + cur_rel, start + last_good_rel)
            if trimmed is not None:
                result.append((trimmed[0], trimmed[1], section_title))
            cur_rel = last_good_rel
            while cur_rel < len(slice_text) and slice_text[cur_rel].isspace():
                cur_rel += 1
        trimmed = _trim_span(text, start + cur_rel, end)
        if trimmed is not None:
            result.append((trimmed[0], trimmed[1], section_title))

    return result if result else [(start, end, section_title)]


def chunk_document(
    text: str,
    min_chars: int = TARGET_MIN_CHARS,
    max_chars: int = TARGET_MAX_CHARS,
) -> list[Chunk]:
    """Split normalized document text into structural chunks of ~300-900 chars.

    Guarantees: `text[chunk.start_char:chunk.end_char] == chunk.text` for every chunk.
    """
    if not text or not text.strip():
        return []

    raw_blocks = _split_into_blocks(text)
    if not raw_blocks:
        return []

    # First split any single block larger than max_chars at sentence boundaries
    sized_blocks: list[tuple[int, int, Optional[str]]] = []
    for s, e, sec in raw_blocks:
        sized_blocks.extend(_split_oversized_span(text, s, e, sec, max_chars))

    # Merge tiny adjacent blocks up to max_chars (preferring <= max_chars)
    merged: list[tuple[int, int, Optional[str]]] = []
    cur_s, cur_e, cur_sec = sized_blocks[0]

    for nxt_s, nxt_e, nxt_sec in sized_blocks[1:]:
        combined_len = nxt_e - cur_s
        cur_len = cur_e - cur_s
        # Merge if current chunk is below min_chars and combined fits in max_chars,
        # or if current chunk is just a heading / tiny fragment (< 120 chars)
        if combined_len <= max_chars and (cur_len < min_chars or (nxt_e - nxt_s) < 120):
            cur_e = nxt_e
            if cur_sec is None:
                cur_sec = nxt_sec
        else:
            merged.append((cur_s, cur_e, cur_sec))
            cur_s, cur_e, cur_sec = nxt_s, nxt_e, nxt_sec

    merged.append((cur_s, cur_e, cur_sec))

    return [
        Chunk(
            text=text[s:e],
            start_char=s,
            end_char=e,
            section_title=sec,
        )
        for s, e, sec in merged
    ]
