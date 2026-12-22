"""End-to-end integration tests against real Postgres + pgvector."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import delete, select

from truthguard.api.main import app
from truthguard.ingestion.ingest import ingest_file
from truthguard.ingestion.parsers import parse_txt
from truthguard.ledger.db import get_session
from truthguard.ledger.models import Claim, Document, RejectedClaim, SupersessionLink

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"


class _FakeMessages:
    """Mimics `anthropic.Anthropic().messages` for deterministic offline tests."""

    def create(self, **kwargs: Any) -> Any:
        user_msg: str = kwargs["messages"][0]["content"]
        claims: list[dict[str, Any]] = []

        if "minimum attendance requirement of 75%" in user_msg:
            claims.append(
                {
                    "claim_text": "UG students must maintain a minimum attendance requirement of 75% in each semester.",
                    "subject": "UG students",
                    "predicate": "minimum_attendance",
                    "value": "75%",
                    "quote": "All undergraduate (UG) students must maintain a minimum attendance requirement of 75% in each semester to be eligible for end-semester examinations.",
                    "qualifiers": {"period": "each semester"},
                    "supersedes_hint": None,
                }
            )
            # Deliberately bad claim 1: hallucinated quote
            claims.append(
                {
                    "claim_text": "PG students must maintain 85% attendance.",
                    "subject": "PG students",
                    "predicate": "minimum_attendance",
                    "value": "85%",
                    "quote": "Postgraduate students are required to keep 85% attendance.",
                    "qualifiers": {},
                    "supersedes_hint": None,
                }
            )
            # Deliberately bad claim 2: value not present in quote
            claims.append(
                {
                    "claim_text": "UG students must maintain 80% attendance.",
                    "subject": "UG students",
                    "predicate": "minimum_attendance",
                    "value": "80%",
                    "quote": "All undergraduate (UG) students must maintain a minimum attendance requirement of 75% in each semester",
                    "qualifiers": {},
                    "supersedes_hint": None,
                }
            )

        if "supersedes Attendance Circular 2022" in user_msg:
            claims.append(
                {
                    "claim_text": "Attendance Circular 2024 supersedes Attendance Circular 2022.",
                    "subject": "Attendance Circular 2024",
                    "predicate": "supersedes_document",
                    "value": "Attendance Circular 2022",
                    "quote": "This circular supersedes Attendance Circular 2022 (Ref: ACAD/ATT/2022/01) with immediate effect.",
                    "qualifiers": {},
                    "supersedes_hint": "Attendance Circular 2022 (Ref: ACAD/ATT/2022/01)",
                }
            )
        if "minimum attendance requirement of 70%" in user_msg:
            claims.append(
                {
                    "claim_text": "UG students must maintain a minimum attendance requirement of 70% in each semester.",
                    "subject": "UG students",
                    "predicate": "minimum_attendance",
                    "value": "70%",
                    "quote": "All undergraduate (UG) students must maintain a minimum attendance requirement of 70% in each semester to be eligible for end-semester examinations.",
                    "qualifiers": {"period": "each semester"},
                    "supersedes_hint": None,
                }
            )

        if "Rs 1200 per semester" in user_msg:
            claims.append(
                {
                    "claim_text": "The semester examination fee for all students is Rs 1200.",
                    "subject": "semester examination fee",
                    "predicate": "fee_amount",
                    "value": "Rs 1200",
                    "quote": "The semester examination fee for all students is Rs 1200 per semester.",
                    "qualifiers": {},
                    "supersedes_hint": None,
                }
            )
        if "2024-04-15" in user_msg:
            claims.append(
                {
                    "claim_text": "The last date for payment of the examination fee is 2024-04-15.",
                    "subject": "examination fee payment",
                    "predicate": "payment_deadline",
                    "value": "2024-04-15",
                    "quote": "The last date for payment of the examination fee without late fine is 2024-04-15.",
                    "qualifiers": {"deadline": "2024-04-15"},
                    "supersedes_hint": None,
                }
            )

        if "Rs 1500 per semester" in user_msg:
            claims.append(
                {
                    "claim_text": "The semester examination fee for all students is Rs 1500.",
                    "subject": "semester examination fee",
                    "predicate": "fee_amount",
                    "value": "Rs 1500",
                    "quote": "The semester examination fee for all students is Rs 1500 per semester.",
                    "qualifiers": {},
                    "supersedes_hint": None,
                }
            )

        if "minimum attendance requirement of 65%" in user_msg:
            claims.append(
                {
                    "claim_text": "UG students require a minimum attendance requirement of 65% per semester according to FAQ.",
                    "subject": "UG students",
                    "predicate": "minimum_attendance",
                    "value": "65%",
                    "unit": "%",
                    "scope": "UG",
                    "quote": "According to the student FAQ, undergraduate (UG) students require a minimum attendance requirement of 65% per semester.",
                    "qualifiers": {"applies_to": "UG"},
                    "supersedes_hint": None,
                }
            )
        if "Contractor staff must maintain" in user_msg:
            claims.append(
                {
                    "claim_text": "Contractor staff must maintain a minimum attendance requirement of 90% on-site per month.",
                    "subject": "contractor staff",
                    "predicate": "minimum_attendance",
                    "value": "90%",
                    "unit": "%",
                    "scope": "contractor",
                    "quote": "Contractor staff must maintain a minimum attendance requirement of 90% on-site per month.",
                    "qualifiers": {"applies_to": "contractor"},
                    "supersedes_hint": None,
                }
            )
        if "minimum attendance requirement of 80%" in user_msg:
            claims.append(
                {
                    "claim_text": "UG students must maintain a minimum attendance requirement of 80% in each semester according to Dean Office email.",
                    "subject": "UG students",
                    "predicate": "minimum_attendance",
                    "value": "80%",
                    "unit": "%",
                    "scope": "UG",
                    "quote": "all undergraduate (UG) students must maintain a minimum attendance requirement of 80% in each semester.",
                    "qualifiers": {"applies_to": "UG"},
                    "supersedes_hint": None,
                }
            )

        payload = json.dumps({"claims": claims})
        return SimpleNamespace(content=[SimpleNamespace(text=payload)])


class FakeLLM:
    """Injectable fake Anthropic client."""

    def __init__(self) -> None:
        self.messages = _FakeMessages()


@pytest.fixture(autouse=True)
def _clean_fixture_docs() -> None:
    """Remove any existing fixture documents before and after E2E test runs."""
    hashes = [parse_txt(p).content_hash for p in FIXTURES_DIR.glob("*.txt")]
    with get_session() as session:
        session.execute(delete(Document).where(Document.content_hash.in_(hashes)))
        session.commit()
    yield
    with get_session() as session:
        session.execute(delete(Document).where(Document.content_hash.in_(hashes)))
        session.commit()


def test_ingest_e2e_all_fixtures_and_idempotency(tmp_path: Path) -> None:
    fake_llm = FakeLLM()
    fixture_files = sorted(FIXTURES_DIR.glob("*.txt"))
    assert len(fixture_files) == 6

    reports = []
    for fpath in fixture_files:
        meta = json.loads(Path(f"{fpath}.meta.json").read_text(encoding="utf-8"))
        report = ingest_file(
            fpath,
            meta=meta,
            llm_client=fake_llm,
            use_cache=False,
            cache_dir=tmp_path,
        )
        reports.append(report)
        assert report.skipped is False
        assert report.pass_rate > 0.0

    # Attendance 2022 had 1 valid + 2 bad claims -> 2 rejected
    att_2022_report = next(r for r in reports if r.title == "Attendance Circular 2022")
    assert att_2022_report.proposed == 3
    assert att_2022_report.verified == 1
    assert att_2022_report.rejected == 2

    # Verify DB invariants
    with get_session() as session:
        docs = {d.doc_id: d for d in session.scalars(select(Document)).all()}
        claims = list(session.scalars(select(Claim)).all())
        rejections = list(session.scalars(select(RejectedClaim)).all())
        links = list(session.scalars(select(SupersessionLink)).all())

        assert len(claims) >= 6
        for c in claims:
            doc = docs[c.doc_id]
            assert c.quote in doc.full_text[c.start_char : c.end_char]
            assert c.embedding is not None
            assert len(c.embedding) == 384

        reasons = {r.reason for r in rejections}
        assert "QUOTE_NOT_FOUND" in reasons
        assert "VALUE_MISMATCH" in reasons

        methods = {lnk.method for lnk in links}
        assert "explicit" in methods
        assert "date_order" in methods

    # Idempotency: re-ingest is a no-op
    meta_2022 = json.loads(
        (FIXTURES_DIR / "attendance_2022.txt.meta.json").read_text(encoding="utf-8")
    )
    re_report = ingest_file(
        FIXTURES_DIR / "attendance_2022.txt",
        meta=meta_2022,
        llm_client=fake_llm,
        use_cache=False,
        cache_dir=tmp_path,
    )
    assert re_report.skipped is True
    assert re_report.verified == 0

    # FastAPI endpoints smoke test
    client = TestClient(app)
    assert client.get("/health").status_code == 200
    assert len(client.get("/documents").json()) >= 4
    assert len(client.get("/claims?subject=UG").json()) >= 2
    assert client.get("/conflicts").status_code == 200
