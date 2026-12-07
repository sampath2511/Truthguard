"""Unit tests for truthguard.ingestion.verifier."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

from truthguard.ingestion.chunker import Chunk
from truthguard.ingestion.verifier import Rejection, VerifiedClaim, verify_claim


@dataclass
class DummyClaim:
    claim_text: str
    subject: str
    predicate: str
    value: str
    quote: str
    qualifiers: dict[str, Any]
    supersedes_hint: Optional[str] = None


def _make_chunk() -> Chunk:
    prefix = "HEADER\n\n"
    body = (
        "All undergraduate (UG) students must maintain a minimum attendance "
        "requirement of 75% in each semester. The fee is Rs 1200 and/or Rs 1500 "
        "depending on late fine. Last date is 2024-04-15."
    )
    return Chunk(
        text=body,
        start_char=len(prefix),
        end_char=len(prefix) + len(body),
        section_title="1. Attendance",
    )


def test_verifier_good_claim_passes_with_absolute_offsets() -> None:
    chunk = _make_chunk()
    quote = "minimum attendance requirement of 75% in each semester"
    claim = DummyClaim(
        claim_text="UG students must maintain 75% attendance.",
        subject="UG students",
        predicate="minimum_attendance",
        value="75%",
        quote=quote,
        qualifiers={"effective_date": "April 15, 2024"},
    )
    res = verify_claim(claim, chunk)
    assert isinstance(res, VerifiedClaim)
    assert res.start_char == chunk.start_char + chunk.text.index(quote)
    assert res.end_char == res.start_char + len(quote)
    assert res.qualifiers["effective_date"] == "2024-04-15"
    assert res.needs_review is False


def test_verifier_rejects_hallucinated_quote() -> None:
    chunk = _make_chunk()
    claim = DummyClaim(
        claim_text="PG students need 80% attendance.",
        subject="PG students",
        predicate="minimum_attendance",
        value="80%",
        quote="PG students must maintain 80% attendance.",
        qualifiers={},
    )
    res = verify_claim(claim, chunk)
    assert isinstance(res, Rejection)
    assert res.reason == "QUOTE_NOT_FOUND"


def test_verifier_rejects_value_mismatch() -> None:
    chunk = _make_chunk()
    claim = DummyClaim(
        claim_text="UG students must maintain 80% attendance.",
        subject="UG students",
        predicate="minimum_attendance",
        value="80%",
        quote="minimum attendance requirement of 75% in each semester",
        qualifiers={},
    )
    res = verify_claim(claim, chunk)
    assert isinstance(res, Rejection)
    assert res.reason == "VALUE_MISMATCH"


def test_verifier_accepts_fuzzy_whitespace_quote() -> None:
    chunk = _make_chunk()
    claim = DummyClaim(
        claim_text="UG students must maintain 75% attendance.",
        subject="UG students",
        predicate="minimum_attendance",
        value="75%",
        quote="minimum   attendance\nrequirement  of  75%  in each semester",
        qualifiers={},
    )
    res = verify_claim(claim, chunk)
    assert isinstance(res, VerifiedClaim)
    assert res.quote in chunk.text


def test_verifier_flags_compound_claim_needs_review() -> None:
    chunk = _make_chunk()
    claim = DummyClaim(
        claim_text="The fee is Rs 1200 and/or Rs 1500.",
        subject="semester examination fee",
        predicate="fee_amount",
        value="Rs 1200 or Rs 1500",
        quote="The fee is Rs 1200 and/or Rs 1500 depending on late fine.",
        qualifiers={},
    )
    res = verify_claim(claim, chunk)
    assert isinstance(res, VerifiedClaim)
    assert res.needs_review is True


def test_verifier_drops_duplicate() -> None:
    chunk = _make_chunk()
    seen: set[tuple[str, str, str, str]] = set()
    claim = DummyClaim(
        claim_text="UG students must maintain 75% attendance.",
        subject="UG students",
        predicate="minimum_attendance",
        value="75%",
        quote="minimum attendance requirement of 75% in each semester",
        qualifiers={},
    )
    res1 = verify_claim(claim, chunk, doc_id="doc-1", seen_keys=seen)
    res2 = verify_claim(claim, chunk, doc_id="doc-1", seen_keys=seen)
    assert isinstance(res1, VerifiedClaim)
    assert isinstance(res2, Rejection)
    assert res2.reason == "DUPLICATE_CLAIM"
