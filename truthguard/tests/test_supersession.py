"""Unit tests for truthguard.ingestion.supersession."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import date
from typing import Optional

from truthguard.ingestion.supersession import explicit_links, implicit_candidates


@dataclass
class FakeDoc:
    doc_id: uuid.UUID
    title: str
    issue_date: Optional[date]
    effective_date: Optional[date]
    full_text: str = ""
    version: Optional[str] = None


@dataclass
class FakeClaim:
    claim_id: uuid.UUID
    doc_id: uuid.UUID
    subject: str
    predicate: str
    value: str
    quote: str
    supersedes_hint: Optional[str] = None


def test_explicit_supersession_link_2024_to_2022() -> None:
    d22 = FakeDoc(
        doc_id=uuid.uuid4(),
        title="Attendance Circular 2022",
        issue_date=date(2022, 6, 1),
        effective_date=date(2022, 6, 1),
        full_text="Ref: ACAD/ATT/2022/01",
    )
    d24 = FakeDoc(
        doc_id=uuid.uuid4(),
        title="Attendance Circular 2024",
        issue_date=date(2024, 7, 1),
        effective_date=date(2024, 7, 1),
        full_text="Ref: ACAD/ATT/2024/05",
    )
    c22 = FakeClaim(
        claim_id=uuid.uuid4(),
        doc_id=d22.doc_id,
        subject="UG students",
        predicate="minimum_attendance",
        value="75%",
        quote="minimum attendance requirement of 75%",
    )
    c24_sup = FakeClaim(
        claim_id=uuid.uuid4(),
        doc_id=d24.doc_id,
        subject="Attendance Circular 2024",
        predicate="supersedes_document",
        value="Attendance Circular 2022",
        quote="This circular supersedes Attendance Circular 2022 (Ref: ACAD/ATT/2022/01) with immediate effect.",
        supersedes_hint="Attendance Circular 2022 (Ref: ACAD/ATT/2022/01)",
    )
    c24_val = FakeClaim(
        claim_id=uuid.uuid4(),
        doc_id=d24.doc_id,
        subject="UG students",
        predicate="minimum_attendance",
        value="70%",
        quote="minimum attendance requirement of 70%",
    )

    links = explicit_links([c22, c24_sup, c24_val], [d22, d24])
    assert len(links) == 1
    assert links[0].new_claim_id == c24_val.claim_id
    assert links[0].old_claim_id == c22.claim_id
    assert links[0].link_type == "supersedes"
    assert links[0].method == "explicit"


def test_implicit_fee_pair_yields_date_ordered_link() -> None:
    d_notice = FakeDoc(
        doc_id=uuid.uuid4(),
        title="Exam Fee Notice",
        issue_date=date(2024, 3, 10),
        effective_date=date(2024, 3, 10),
    )
    d_rev = FakeDoc(
        doc_id=uuid.uuid4(),
        title="Exam Fee Revision",
        issue_date=date(2024, 3, 20),
        effective_date=date(2024, 3, 20),
    )
    c_old = FakeClaim(
        claim_id=uuid.uuid4(),
        doc_id=d_notice.doc_id,
        subject="semester examination fee",
        predicate="fee_amount",
        value="Rs 1200",
        quote="The semester examination fee for all students is Rs 1200 per semester.",
    )
    c_new = FakeClaim(
        claim_id=uuid.uuid4(),
        doc_id=d_rev.doc_id,
        subject="semester examination fee",
        predicate="fee_amount",
        value="Rs 1500",
        quote="The semester examination fee for all students is Rs 1500 per semester.",
    )

    links = implicit_candidates([c_old, c_new], [d_notice, d_rev])
    assert len(links) == 1
    assert links[0].new_claim_id == c_new.claim_id
    assert links[0].old_claim_id == c_old.claim_id
    assert links[0].link_type == "supersedes"
    assert links[0].method == "date_order"


def test_equal_or_missing_dates_never_auto_resolve() -> None:
    d1 = FakeDoc(
        doc_id=uuid.uuid4(),
        title="Policy A",
        issue_date=date(2024, 5, 1),
        effective_date=date(2024, 5, 1),
    )
    d2 = FakeDoc(
        doc_id=uuid.uuid4(),
        title="Policy B",
        issue_date=date(2024, 5, 1),
        effective_date=date(2024, 5, 1),
    )
    c1 = FakeClaim(
        claim_id=uuid.uuid4(),
        doc_id=d1.doc_id,
        subject="hostel curfew",
        predicate="curfew_time",
        value="10:00 PM",
        quote="Hostel curfew is 10:00 PM.",
    )
    c2 = FakeClaim(
        claim_id=uuid.uuid4(),
        doc_id=d2.doc_id,
        subject="hostel curfew",
        predicate="curfew_time",
        value="11:00 PM",
        quote="Hostel curfew is 11:00 PM.",
    )

    links = implicit_candidates([c1, c2], [d1, d2])
    assert len(links) == 1
    assert links[0].link_type == "conflict"
    assert links[0].method == "implicit_conflict"
