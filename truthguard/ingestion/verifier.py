"""Deterministic code-based verifier for LLM-proposed claims."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Optional, Protocol
from uuid import UUID

import dateparser
from dateparser.search import search_dates
from rapidfuzz import fuzz

from truthguard.ingestion.chunker import Chunk

logger = logging.getLogger(__name__)

_ISO_DATE_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
_SLASH_DATE_RE = re.compile(r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b")
_MONTH_DATE_RE = re.compile(
    r"\b(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
    r"\s+\d{1,2}(?:st|nd|rd|th)?,?\s+\d{4}\b",
    re.IGNORECASE,
)
_NUMBER_RE = re.compile(r"\d+(?:,\d{3})*(?:\.\d+)?%?")
_AND_OR_RE = re.compile(r"\band/or\b", re.IGNORECASE)
_DATE_QUALIFIER_KEY_RE = re.compile(
    r"^(?:effective_from|effective_to|valid_from|valid_to|from_date|to_date|from|to|.*(?:date|since|until|expiry).*)$",
    re.IGNORECASE,
)


class ClaimLike(Protocol):
    """Structural protocol for proposed claims."""

    claim_text: str
    subject: str
    predicate: str
    value: str
    quote: str
    qualifiers: dict[str, Any]
    supersedes_hint: Optional[str]


@dataclass(frozen=True)
class VerifiedClaim:
    """A claim that has passed all deterministic verification checks."""

    claim_text: str
    subject: str
    predicate: str
    value: str
    quote: str
    start_char: int
    end_char: int
    section_title: Optional[str]
    qualifiers: dict[str, Any] = field(default_factory=dict)
    supersedes_hint: Optional[str] = None
    unit: Optional[str] = None
    scope: Optional[str] = None
    effective_from: Optional[date] = None
    effective_to: Optional[date] = None
    needs_review: bool = False
    verified: bool = True


@dataclass(frozen=True)
class Rejection:
    """A rejected claim proposal with a machine-readable reason code."""

    reason: str
    detail: str = ""
    raw_claim: dict[str, Any] = field(default_factory=dict)


def normalize_key_part(text: str) -> str:
    """Normalize a subject, predicate, or value string for deduplication and matching."""
    return re.sub(r"\s+", " ", text.strip().lower())


def dedup_key(
    doc_id: str | UUID | None, subject: str, predicate: str, value: str
) -> tuple[str, str, str, str]:
    """Compute the canonical deduplication key for a claim within a document."""
    return (
        str(doc_id or ""),
        normalize_key_part(subject),
        normalize_key_part(predicate),
        normalize_key_part(value),
    )


def _build_norm_index_map(text: str) -> tuple[str, list[int]]:
    """Collapse whitespace to single spaces while mapping each normalized char to `text` index."""
    norm_chars: list[str] = []
    orig_indices: list[int] = []
    prev_space = True  # strip leading spaces

    for i, ch in enumerate(text):
        if ch.isspace():
            if not prev_space:
                norm_chars.append(" ")
                orig_indices.append(i)
                prev_space = True
        else:
            norm_chars.append(ch)
            orig_indices.append(i)
            prev_space = False

    if norm_chars and norm_chars[-1] == " ":
        norm_chars.pop()
        orig_indices.pop()

    return "".join(norm_chars), orig_indices


def _locate_quote_in_chunk(quote: str, chunk_text: str) -> tuple[int, int] | None:
    """Locate `quote` in `chunk_text` using exact, whitespace-normalized, or fuzzy >=95 match."""
    if not quote or not chunk_text:
        return None

    # 1. Exact match
    idx = chunk_text.find(quote)
    if idx != -1:
        return idx, idx + len(quote)

    # 2. Whitespace-normalized match
    norm_chunk, orig_indices = _build_norm_index_map(chunk_text)
    norm_quote = re.sub(r"\s+", " ", quote.strip())
    if not norm_quote or not norm_chunk:
        return None

    n_idx = norm_chunk.find(norm_quote)
    if n_idx == -1:
        n_idx = norm_chunk.lower().find(norm_quote.lower())
    if n_idx != -1:
        n_end = n_idx + len(norm_quote)
        rel_start = orig_indices[n_idx]
        rel_end = orig_indices[n_end - 1] + 1
        return rel_start, rel_end

    # 3. Fuzzy partial_ratio >= 95
    alignment = fuzz.partial_ratio_alignment(norm_quote, norm_chunk)
    if alignment is not None and alignment.score >= 95:
        d_start = alignment.dest_start
        d_end = alignment.dest_end
        if 0 <= d_start < d_end <= len(orig_indices):
            rel_start = orig_indices[d_start]
            rel_end = orig_indices[d_end - 1] + 1
            return rel_start, rel_end

    return None


def _extract_dates(text: str) -> set[date]:
    """Extract calendar dates from text using explicit patterns and dateparser."""
    found: set[date] = set()
    for pat in (_ISO_DATE_RE, _SLASH_DATE_RE, _MONTH_DATE_RE):
        for match in pat.findall(text):
            parsed = dateparser.parse(match)
            if parsed is not None:
                found.add(parsed.date())

    if not found:
        return found

    # Also run search_dates for any additional natural-language dates
    try:
        sd = search_dates(text)
        if sd:
            for matched_str, dt in sd:
                if any(ch.isdigit() for ch in matched_str) and len(matched_str) >= 6:
                    found.add(dt.date())
    except Exception:
        pass
    return found


def _strip_date_substrings(text: str) -> str:
    """Remove explicit date substrings so date components are not double-counted as numbers."""
    cleaned = _ISO_DATE_RE.sub(" ", text)
    cleaned = _SLASH_DATE_RE.sub(" ", cleaned)
    cleaned = _MONTH_DATE_RE.sub(" ", cleaned)
    return cleaned


def _check_value_in_quote(value: str, quote: str) -> bool:
    """Verify every number, percentage, and date in `value` appears in `quote`."""
    value_dates = _extract_dates(value)
    if value_dates:
        quote_dates = _extract_dates(quote)
        if not value_dates.issubset(quote_dates):
            return False

    # Check non-date numbers and percentages
    val_no_dates = _strip_date_substrings(value)
    numbers = _NUMBER_RE.findall(val_no_dates)
    if not numbers:
        return True

    quote_clean = quote.replace(",", "")
    quote_lower = quote_clean.lower()

    for num_token in numbers:
        num_clean = num_token.replace(",", "")
        if num_clean.endswith("%"):
            bare = num_clean[:-1]
            if num_clean in quote_clean:
                continue
            if bare in quote_clean and ("%" in quote_clean or "percent" in quote_lower):
                continue
            return False
        else:
            # Word-boundary-aware check so "75" doesn't match "750"
            pattern = re.compile(rf"(?<!\d){re.escape(num_clean)}(?!\d)")
            if not pattern.search(quote_clean):
                return False

    return True


def _normalize_qualifiers(qualifiers: dict[str, Any] | None) -> tuple[bool, dict[str, Any]]:
    """Validate and normalize date-like qualifiers to ISO-8601 strings."""
    if not qualifiers:
        return True, {}
    if not isinstance(qualifiers, dict):
        return False, {}

    normalized: dict[str, Any] = {}
    for k, v in qualifiers.items():
        if v is None:
            continue
        is_date_key = bool(_DATE_QUALIFIER_KEY_RE.search(str(k)))
        looks_like_date = isinstance(v, str) and bool(
            _ISO_DATE_RE.search(v)
            or _SLASH_DATE_RE.search(v)
            or _MONTH_DATE_RE.search(v)
        )
        if is_date_key or looks_like_date:
            if isinstance(v, date):
                normalized[k] = v.isoformat()
            elif isinstance(v, str):
                parsed = dateparser.parse(v)
                if parsed is None:
                    return False, {}
                normalized[k] = parsed.date().isoformat()
            else:
                return False, {}
        else:
            normalized[k] = v
    return True, normalized


def _is_compound_claim(claim_text: str, value: str) -> bool:
    """Return True if claim should be flagged needs_review for non-atomicity."""
    if _AND_OR_RE.search(claim_text):
        return True
    val_no_dates = _strip_date_substrings(value)
    distinct_nums = {n.replace(",", "") for n in _NUMBER_RE.findall(val_no_dates)}
    if len(distinct_nums) > 1:
        return True
    return False


def _parse_optional_claim_date(val: Any) -> Optional[date]:
    """Parse an optional claim date without rejecting if absent or unparseable."""
    if val is None or val == "":
        return None
    if isinstance(val, date):
        return val
    parsed = dateparser.parse(str(val))
    return parsed.date() if parsed is not None else None


def _clean_optional_str(val: Any) -> Optional[str]:
    """Normalize optional metadata string fields."""
    if val is None:
        return None
    s = str(val).strip()
    return s or None


def _claim_to_dict(claim: ClaimLike) -> dict[str, Any]:
    """Convert a ClaimLike object to a plain dict for Rejection audit storage."""
    if hasattr(claim, "model_dump"):
        return claim.model_dump()  # type: ignore[no-any-return]
    return {
        "claim_text": getattr(claim, "claim_text", ""),
        "subject": getattr(claim, "subject", ""),
        "predicate": getattr(claim, "predicate", ""),
        "value": getattr(claim, "value", ""),
        "quote": getattr(claim, "quote", ""),
        "qualifiers": getattr(claim, "qualifiers", {}),
        "supersedes_hint": getattr(claim, "supersedes_hint", None),
    }


def verify_claim(
    claim: ClaimLike,
    chunk: Chunk,
    doc_id: str | UUID | None = None,
    seen_keys: set[tuple[str, str, str, str]] | None = None,
) -> VerifiedClaim | Rejection:
    """Verify a proposed claim against its source chunk using deterministic rules.

    Checks in order:
      1. Span: locate quote in chunk.text and compute absolute document offsets.
      2. Value: every number, percentage, and date in value must appear in quote.
      3. Schema: required fields non-empty; qualifier dates parseable & ISO-normalized.
      4. Atomicity: flag needs_review=True for multiple numbers or 'and/or'.
      5. Dedup: reject duplicate (doc_id, subject, predicate, value) if seen_keys provided.
    """
    raw = _claim_to_dict(claim)

    # Pre-check empty quote before span search
    quote_str = (claim.quote or "").strip()
    if not quote_str:
        return Rejection(
            reason="SCHEMA_INVALID",
            detail="Empty quote field",
            raw_claim=raw,
        )

    # 1. Span verification
    span = _locate_quote_in_chunk(quote_str, chunk.text)
    if span is None:
        return Rejection(
            reason="QUOTE_NOT_FOUND",
            detail=f"Quote not found in chunk: {quote_str[:120]!r}",
            raw_claim=raw,
        )
    rel_start, rel_end = span
    abs_start = chunk.start_char + rel_start
    abs_end = chunk.start_char + rel_end
    matched_quote = chunk.text[rel_start:rel_end]

    # 2. Value verification
    value_str = (claim.value or "").strip()
    if not value_str:
        return Rejection(
            reason="SCHEMA_INVALID",
            detail="Empty value field",
            raw_claim=raw,
        )
    if not _check_value_in_quote(value_str, matched_quote):
        return Rejection(
            reason="VALUE_MISMATCH",
            detail=f"Value {value_str!r} numbers/dates not found in quote {matched_quote!r}",
            raw_claim=raw,
        )

    # 3. Schema verification
    claim_text = (claim.claim_text or "").strip()
    subject = (claim.subject or "").strip()
    predicate = (claim.predicate or "").strip()
    if not (claim_text and subject and predicate):
        return Rejection(
            reason="SCHEMA_INVALID",
            detail="Required field(s) claim_text, subject, or predicate are empty",
            raw_claim=raw,
        )

    ok_qual, norm_qualifiers = _normalize_qualifiers(claim.qualifiers)
    if not ok_qual:
        return Rejection(
            reason="INVALID_QUALIFIER_DATE",
            detail=f"Unparseable date in qualifiers: {claim.qualifiers!r}",
            raw_claim=raw,
        )

    # 4. Atomicity check (flag, do not reject)
    needs_review = _is_compound_claim(claim_text, value_str)

    # 5. Deduplication check
    key = dedup_key(doc_id, subject, predicate, value_str)
    if seen_keys is not None:
        if key in seen_keys:
            return Rejection(
                reason="DUPLICATE_CLAIM",
                detail=f"Duplicate claim key: {key!r}",
                raw_claim=raw,
            )
        seen_keys.add(key)

    return VerifiedClaim(
        claim_text=claim_text,
        subject=subject,
        predicate=predicate,
        value=value_str,
        quote=matched_quote,
        start_char=abs_start,
        end_char=abs_end,
        section_title=chunk.section_title,
        qualifiers=norm_qualifiers,
        supersedes_hint=claim.supersedes_hint,
        unit=_clean_optional_str(getattr(claim, "unit", None)),
        scope=_clean_optional_str(getattr(claim, "scope", None)),
        effective_from=_parse_optional_claim_date(getattr(claim, "effective_from", None)),
        effective_to=_parse_optional_claim_date(getattr(claim, "effective_to", None)),
        needs_review=needs_review,
        verified=True,
    )
