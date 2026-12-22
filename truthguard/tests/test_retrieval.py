"""Tests for Step 2 TruthGuard migration, hybrid search, filters, key mapping, and API."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import uuid
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, delete, select, text
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session

from truthguard.api.main import app
from truthguard.ingestion.ingest import ingest_file
from truthguard.ingestion.parsers import parse_txt
from truthguard.ledger.db import get_database_url, get_session
from truthguard.ledger.embeddings import embed
from truthguard.ledger.models import Claim, Document, DocumentChunk
from truthguard.retrieval.query_analysis import (
    build_query_plan,
    extract_content_tokens,
    filter_valid_ledger_keys,
    normalize_question,
)
from truthguard.retrieval.retriever import retrieve
from truthguard.retrieval.search import _keyword_query_string
from truthguard.tests.test_ingest_e2e import FIXTURES_DIR, FakeLLM


def _seed_all_fixtures() -> dict[str, str]:
    """Ingest all 6 fixture documents via FakeLLM and return title -> doc_id map."""
    llm = FakeLLM()
    doc_ids: dict[str, str] = {}
    for fpath in sorted(FIXTURES_DIR.glob("*.txt")):
        meta = json.loads(Path(f"{fpath}.meta.json").read_text(encoding="utf-8"))
        rep = ingest_file(fpath, meta=meta, llm_client=llm, use_cache=False)
        if rep.doc_id:
            doc_ids[rep.title] = rep.doc_id
    return doc_ids


@pytest.fixture()
def seeded_ledger():
    """Provide a Postgres ledger seeded with the 6 fixture docs, cleaned up afterwards."""
    hashes = [parse_txt(p).content_hash for p in FIXTURES_DIR.glob("*.txt")]
    with get_session() as session:
        session.execute(delete(Document).where(Document.content_hash.in_(hashes)))
        session.commit()

    doc_ids = _seed_all_fixtures()
    yield doc_ids

    with get_session() as session:
        session.execute(delete(Document).where(Document.content_hash.in_(hashes)))
        session.commit()


def test_migration() -> None:
    """Upgrading from 0001 to 0002 works on a DB with existing rows and backfills fields."""
    base_url = make_url(get_database_url())
    tmp_db_name = f"truthguard_mig_{uuid.uuid4().hex[:8]}"
    admin_url = base_url.set(database="postgres")
    test_url = base_url.set(database=tmp_db_name)

    admin_engine = create_engine(admin_url, isolation_level="AUTOCOMMIT")
    with admin_engine.connect() as conn:
        conn.execute(text(f'CREATE DATABASE "{tmp_db_name}"'))

    env = os.environ.copy()
    env["DATABASE_URL"] = test_url.render_as_string(hide_password=False)
    truthguard_dir = Path(__file__).resolve().parent.parent

    try:
        subprocess.run(
            [sys.executable, "-m", "alembic", "upgrade", "0001_initial"],
            cwd=str(truthguard_dir),
            env=env,
            check=True,
            capture_output=True,
            text=True,
        )

        # Insert pre-migration Document + Claim rows under 0001 schema
        tmp_engine = create_engine(test_url)
        doc_id = uuid.uuid4()
        claim_id = uuid.uuid4()
        with tmp_engine.begin() as conn:
            conn.execute(
                text(
                    """
                    INSERT INTO documents (doc_id, title, issuer, doc_type, issue_date, effective_date, content_hash, full_text)
                    VALUES (:doc_id, 'Legacy Policy', 'Board', 'policy', '2023-01-01', '2023-02-01', 'legacyhash123', 'Policy text 75%.')
                    """
                ),
                {"doc_id": doc_id},
            )
            conn.execute(
                text(
                    """
                    INSERT INTO claims (claim_id, doc_id, claim_text, subject, predicate, value, qualifiers, quote, start_char, end_char, page, verified, needs_review)
                    VALUES (:claim_id, :doc_id, 'UG attendance 75%', 'UG students', 'minimum_attendance', '75%', '{"effective_from": "2023-03-15", "applies_to": "UG"}'::jsonb, 'Policy text 75%.', 0, 16, 1, true, false)
                    """
                ),
                {"claim_id": claim_id, "doc_id": doc_id},
            )
        tmp_engine.dispose()

        subprocess.run(
            [sys.executable, "-m", "alembic", "upgrade", "0002_chunks_and_claim_fields"],
            cwd=str(truthguard_dir),
            env=env,
            check=True,
            capture_output=True,
            text=True,
        )

        check_engine = create_engine(test_url)
        with Session(check_engine) as s:
            row = s.execute(
                text(
                    "SELECT effective_from, authority_tier, scope, status, review_state FROM claims WHERE claim_id = :cid"
                ),
                {"cid": claim_id},
            ).mappings().one()
            assert row["effective_from"] == date(2023, 3, 15)
            assert row["authority_tier"] == 2
            assert row["scope"] == "UG"
            assert row["status"] == "approved"
            assert row["review_state"] == "auto_accepted"

            chunks_exists = s.execute(
                text("SELECT to_regclass('public.chunks')")
            ).scalar()
            assert chunks_exists == "chunks"
        check_engine.dispose()
    finally:
        with admin_engine.connect() as conn:
            conn.execute(
                text(
                    "SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE datname = :db AND pid <> pg_backend_pid()"
                ),
                {"db": tmp_db_name},
            )
            conn.execute(text(f'DROP DATABASE IF EXISTS "{tmp_db_name}"'))
        admin_engine.dispose()


def test_search(seeded_ledger: dict[str, str]) -> None:
    """Keyword query finds Rs 1200, semantic query finds attendance, RRF boosts dual hits."""
    with get_session() as session:
        kw_res = retrieve("Rs 1200", as_of="2024-06-01", session=session)
        assert any(
            c.value == "Rs 1200" and "keyword" in c.matched_by for c in kw_res.claims
        )

        sem_res = retrieve(
            "minimum presence for undergraduates",
            as_of="2024-06-01",
            session=session,
        )
        assert any(c.value in {"75%", "70%"} for c in sem_res.claims)

        # Dual-list RRF verification: add a second doc with a claim that matches vector only
        # vs keyword+vector; the dual-list claim ranks higher
        dual_claim = next(c for c in kw_res.claims if c.value == "Rs 1200")
        assert "keyword" in dual_claim.matched_by
        assert "vector" in dual_claim.matched_by
        single_only_scores = [
            c.fused_score for c in kw_res.claims if len(c.matched_by) == 1
        ]
        if single_only_scores:
            assert dual_claim.fused_score > max(single_only_scores)


def test_filters(seeded_ledger: dict[str, str]) -> None:
    """Date window, withdrawn status exclusion, and scope filtering behave accurately."""
    with get_session() as session:
        # Before 2024-07-01: 75% is in force, 70% is filtered out
        before_res = retrieve(
            "What is the attendance requirement?",
            as_of="2023-01-01",
            session=session,
        )
        before_vals = [c.value for c in before_res.claims]
        assert "75%" in before_vals
        assert "70%" not in before_vals

        # After 2024-07-01: 70% is returned as active top attendance claim
        after_res = retrieve(
            "What is the attendance requirement?",
            as_of="2025-01-01",
            session=session,
        )
        after_vals = [c.value for c in after_res.claims]
        assert "70%" in after_vals

        # Withdrawn claim never returned by default
        doc_id = uuid.UUID(seeded_ledger["Exam Fee Notice"])
        withdrawn_claim = Claim(
            doc_id=doc_id,
            claim_text="Withdrawn fee waiver of Rs 999 for special exams.",
            subject="special exam fee waiver",
            predicate="waiver_amount",
            value="Rs 999",
            status="withdrawn",
            quote="Rs 999",
            start_char=0,
            end_char=6,
            page=1,
            embedding=embed(["Withdrawn fee waiver of Rs 999 for special exams."])[0],
        )
        session.add(withdrawn_claim)
        session.commit()

        w_res = retrieve("Rs 999 special exam fee waiver", as_of="2025-01-01", session=session)
        assert all(c.claim_id != str(withdrawn_claim.claim_id) for c in w_res.claims)

        # Scope filtering: contractor returns 90% contractor claim and flags when no scope
        contractor_res = retrieve(
            "What is the attendance rule for contractor staff?",
            as_of="2025-01-01",
            asker_scope="contractor",
            session=session,
        )
        assert any(c.scope == "contractor" and c.value == "90%" for c in contractor_res.claims)
        assert all(
            c.scope is None or "contractor" in c.scope.lower()
            for c in contractor_res.claims
        )

        noscope_res = retrieve(
            "What is the attendance rule for contractor staff?",
            as_of="2025-01-01",
            asker_scope=None,
            session=session,
        )
        scoped_returned = [c for c in noscope_res.claims if c.scope is not None]
        assert len(scoped_returned) >= 1
        assert all(c.scope_unresolved is True for c in scoped_returned)


def test_key_mapping(seeded_ledger: dict[str, str]) -> None:
    """Attendance question maps to attendance key; nonexistent LLM keys are rejected."""
    with get_session() as session:
        plan = build_query_plan(session, "What is the attendance requirement?")
        key_pairs = {(k.subject, k.attribute) for k in plan.candidate_keys}
        assert ("UG students", "minimum_attendance") in key_pairs

        # LLM proposes one valid key and one hallucinated key
        fake_llm = SimpleNamespace(
            messages=SimpleNamespace(
                create=lambda **kwargs: SimpleNamespace(
                    content=[
                        SimpleNamespace(
                            text=json.dumps(
                                {
                                    "keys": [
                                        {
                                            "subject": "UG students",
                                            "attribute": "minimum_attendance",
                                        },
                                        {
                                            "subject": "Hallucinated Entity",
                                            "attribute": "nonexistent_attr",
                                        },
                                    ]
                                }
                            )
                        )
                    ]
                )
            )
        )
        plan_llm = build_query_plan(
            session,
            "What is the attendance requirement?",
            use_llm_key_mapping=True,
            llm_client=fake_llm,
        )
        llm_pairs = {(k.subject, k.attribute) for k in plan_llm.candidate_keys}
        assert ("Hallucinated Entity", "nonexistent_attr") not in llm_pairs
        assert ("UG students", "minimum_attendance") in llm_pairs

        # Direct verification helper check
        accepted = filter_valid_ledger_keys(
            [("UG students", "minimum_attendance"), ("Fake", "fake_attr")],
            [("UG students", "minimum_attendance")],
        )
        assert accepted == [("UG students", "minimum_attendance")]


def test_same_key_pull(seeded_ledger: dict[str, str]) -> None:
    """Retrieving the 70% claim also surfaces the 75% claim and their supersession link."""
    with get_session() as session:
        res = retrieve(
            "What is the attendance requirement?",
            as_of="2025-01-01",
            session=session,
        )
        all_claims = res.claims + res.same_key_claims
        values = {c.value for c in all_claims}
        assert "70%" in values
        assert "75%" in values

        c70_ids = {c.claim_id for c in all_claims if c.value == "70%"}
        c75_ids = {c.claim_id for c in all_claims if c.value == "75%"}
        assert any(
            lnk.link_type == "supersedes"
            and lnk.new_claim_id in c70_ids
            and lnk.old_claim_id in c75_ids
            for lnk in res.supersession_links
        )


def test_api(seeded_ledger: dict[str, str]) -> None:
    """POST /retrieve validates inputs cleanly and GET /ledger/keys lists keys."""
    client = TestClient(app)

    ok_resp = client.post(
        "/retrieve",
        json={"question": "What is the attendance requirement?", "as_of": "2025-01-01"},
    )
    assert ok_resp.status_code == 200
    body = ok_resp.json()
    assert "claims" in body and len(body["claims"]) >= 1
    assert "supersession_links" in body

    empty_resp = client.post("/retrieve", json={"question": "   "})
    assert empty_resp.status_code == 422

    bad_date_resp = client.post(
        "/retrieve",
        json={"question": "What is the attendance requirement?", "as_of": "2025-99-99"},
    )
    assert bad_date_resp.status_code == 422

    keys_resp = client.get("/ledger/keys")
    assert keys_resp.status_code == 200
    keys_json = keys_resp.json()
    assert any(
        k["subject"] == "UG students" and k["attribute"] == "minimum_attendance"
        for k in keys_json
    )

    scopes_resp = client.get("/ledger/scopes")
    assert scopes_resp.status_code == 200
    scopes_json = scopes_resp.json()
    scope_names = {item["scope"] for item in scopes_json}
    assert "UG" in scope_names
    assert "contractor" in scope_names

    unans_resp = client.post(
        "/retrieve",
        json={"question": "What is the company dress code?", "as_of": "2025-01-01"},
    )
    assert unans_resp.status_code == 200
    unans_json = unans_resp.json()
    assert unans_json["claims"] == []
    assert unans_json["no_relevant_evidence"] is True


def test_scope_hidden_notice_and_no_weak_padding(seeded_ledger: dict[str, str]) -> None:
    """Scope filter reports hidden scopes, drops loose matches, and avoids weak padding."""
    with get_session() as session:
        # 1. With key mapping on attendance, unrelated loose vector hits (Rs 1500, 2024-04-15) are dropped
        att_res = retrieve(
            "What is the attendance requirement?",
            as_of="2025-01-01",
            asker_scope="contractor",
            session=session,
        )
        assert att_res.scope_hidden_count >= 2
        assert "UG" in att_res.scope_hidden_scopes
        returned_vals = {c.value for c in att_res.claims}
        assert "Rs 1500" not in returned_vals
        assert "2024-04-15" not in returned_vals

        # 2. When mapped key claims are all filtered out by scope, report available scopes and do not pad
        doc_id = uuid.UUID(seeded_ledger["Exam Fee Notice"])
        scoped_claim = Claim(
            doc_id=doc_id,
            claim_text="Full-time staff have 24 hours remote lab access.",
            subject="remote lab access",
            predicate="lab_hours",
            value="24 hours",
            scope="full-time",
            status="approved",
            quote="24 hours",
            start_char=0,
            end_char=8,
            page=1,
            embedding=embed(["Full-time staff have 24 hours remote lab access."])[0],
        )
        weak_unscoped = Claim(
            doc_id=doc_id,
            claim_text="Lab tours last 1 hour at the front reception desk.",
            subject="front reception desk",
            predicate="tour_length",
            value="1 hour",
            scope=None,
            status="approved",
            quote="1 hour",
            start_char=0,
            end_char=6,
            page=1,
            embedding=embed(["Lab tours last 1 hour at the front reception desk."])[0],
        )
        session.add_all([scoped_claim, weak_unscoped])
        session.commit()

        empty_res = retrieve(
            "What are the remote lab access hours?",
            as_of="2025-01-01",
            asker_scope="contractor",
            session=session,
        )
        assert empty_res.mapped_key_filtered_empty is True
        assert "full-time" in empty_res.available_scopes_for_keys
        assert empty_res.scope_hidden_count >= 1
        assert "full-time" in empty_res.scope_hidden_scopes
        assert all(c.claim_id != str(weak_unscoped.claim_id) for c in empty_res.claims)
        assert len(empty_res.claims) == 0


def test_stopword_filtering_and_query_normalization() -> None:
    """Stopwords are excluded from keyword queries and WFH expands deterministically."""
    assert normalize_question("  WFH   days per week ") == "work from home days per week"
    assert extract_content_tokens("What is the company dress code?") == ["dress", "code"]
    assert extract_content_tokens("How many days does staff get") == []
    assert _keyword_query_string("What does the company get?") is None
    assert _keyword_query_string("office address") == "office OR address"


def test_calibrated_relevance_should_match_and_should_not_match() -> None:
    """All 8 answerable questions match top-5; all 6 unanswerable return no_relevant_evidence=True."""
    base_url = make_url(get_database_url())
    tmp_db_name = f"truthguard_rel_{uuid.uuid4().hex[:8]}"
    admin_url = base_url.set(database="postgres")
    test_url = base_url.set(database=tmp_db_name)

    admin_engine = create_engine(admin_url, isolation_level="AUTOCOMMIT")
    with admin_engine.connect() as conn:
        conn.execute(text(f'CREATE DATABASE "{tmp_db_name}"'))

    env = os.environ.copy()
    env["DATABASE_URL"] = test_url.render_as_string(hide_password=False)
    truthguard_dir = Path(__file__).resolve().parent.parent

    try:
        subprocess.run(
            [sys.executable, "-m", "alembic", "upgrade", "head"],
            cwd=str(truthguard_dir),
            env=env,
            check=True,
            capture_output=True,
            text=True,
        )

        tmp_engine = create_engine(test_url)
        policy_specs = [
            {
                "title": "Nexora Leave Policy 2025",
                "doc_type": "policy",
                "authority_tier": 2,
                "claims": [
                    (
                        "Full-time employees get 22 days of annual leave per year.",
                        "Full-time employees",
                        "annual_leave",
                        "22",
                        "days",
                        "full-time",
                    ),
                    (
                        "Annual leave must be applied for at least 7 days in advance.",
                        "annual leave",
                        "advance_application_period",
                        "7",
                        "days",
                        None,
                    ),
                    (
                        "Maternity leave is 26 weeks.",
                        "Maternity leave",
                        "leave_duration",
                        "26",
                        "weeks",
                        None,
                    ),
                    (
                        "Employees get 10 days of paid sick leave per year.",
                        "Employees",
                        "sick_leave",
                        "10",
                        "days",
                        None,
                    ),
                ],
            },
            {
                "title": "Nexora Remote Work Policy 2025",
                "doc_type": "policy",
                "authority_tier": 2,
                "claims": [
                    (
                        "Employees may work from home up to 2 days per week.",
                        "Employees",
                        "work_from_home_limit",
                        "2 days per week",
                        "days per week",
                        None,
                    ),
                    (
                        "Core working hours are 10:00 to 15:00 IST on all working days.",
                        "Core working hours",
                        "core_hours",
                        "10:00 to 15:00 IST",
                        None,
                        None,
                    ),
                ],
            },
            {
                "title": "Nexora Travel and Expense Policy 2025",
                "doc_type": "policy",
                "authority_tier": 2,
                "claims": [
                    (
                        "The daily meal allowance for domestic travel is Rs 1,800.",
                        "domestic travel",
                        "daily_meal_allowance",
                        "1800",
                        "Rs",
                        None,
                    ),
                    (
                        "Receipts are mandatory for any single expense above Rs 500.",
                        "receipts",
                        "receipt_requirement_threshold",
                        "Rs 500",
                        "Rs",
                        None,
                    ),
                ],
            },
            {
                "title": "Nexora IT Security Policy 2025",
                "doc_type": "policy",
                "authority_tier": 2,
                "claims": [
                    (
                        "Passwords must be at least 12 characters long.",
                        "passwords",
                        "minimum_length",
                        "12",
                        "characters",
                        None,
                    ),
                ],
            },
        ]

        with Session(tmp_engine) as session:
            for idx, spec in enumerate(policy_specs):
                doc_text = "\n".join(item[0] for item in spec["claims"])
                doc = Document(
                    title=spec["title"],
                    issuer="Nexora HR",
                    doc_type=spec["doc_type"],
                    issue_date=date(2025, 1, 1),
                    effective_date=date(2025, 1, 1),
                    content_hash=f"relhash_{idx}_{uuid.uuid4().hex}",
                    full_text=doc_text,
                )
                session.add(doc)
                session.flush()

                chunk = DocumentChunk(
                    doc_id=doc.doc_id,
                    text=doc_text,
                    start_char=0,
                    end_char=len(doc_text),
                    page=1,
                    section_title=spec["title"],
                    embedding=embed([doc_text])[0],
                )
                session.add(chunk)
                session.flush()

                claim_vecs = embed([item[0] for item in spec["claims"]])
                for (c_text, subj, pred, val, unit, scope), vec in zip(
                    spec["claims"], claim_vecs
                ):
                    start = doc_text.index(c_text)
                    session.add(
                        Claim(
                            doc_id=doc.doc_id,
                            chunk_id=chunk.chunk_id,
                            claim_text=c_text,
                            subject=subj,
                            predicate=pred,
                            value=val,
                            unit=unit,
                            scope=scope,
                            effective_from=date(2025, 1, 1),
                            authority_tier=spec["authority_tier"],
                            status="approved",
                            review_state="auto_accepted",
                            quote=c_text,
                            start_char=start,
                            end_char=start + len(c_text),
                            page=1,
                            embedding=vec,
                        )
                    )
            session.commit()

            should_match_cases = [
                ("annual leave days", {"22", "7"}),
                ("maternity leave", {"26"}),
                ("WFH days per week", {"2 days per week"}),
                ("core hours", {"10:00 to 15:00 IST"}),
                ("meal allowance", {"1800"}),
                ("minimum password length", {"12"}),
                ("receipts above Rs 500", {"Rs 500"}),
                ("How much time off do staff get each year?", {"22"}),
            ]
            for question, expected_vals in should_match_cases:
                res = retrieve(
                    question=question,
                    as_of="2025-06-01",
                    session=session,
                )
                assert res.no_relevant_evidence is False, f"Unexpected empty for {question!r}"
                top5_vals = {c.value for c in res.claims[:5]}
                assert top5_vals & expected_vals, (
                    f"Expected one of {expected_vals} in top-5 for {question!r}, got {top5_vals}"
                )

            should_not_match_questions = [
                "What is the company dress code?",
                "who is the CEO",
                "cafeteria timings",
                "office address",
                "stock options",
                "parental leave for fathers",
            ]
            for question in should_not_match_questions:
                res = retrieve(
                    question=question,
                    as_of="2025-06-01",
                    session=session,
                )
                assert res.claims == [], (
                    f"Expected 0 claims for {question!r}, got {[c.claim_text for c in res.claims]}"
                )
                assert res.no_relevant_evidence is True, (
                    f"Expected no_relevant_evidence=True for {question!r}"
                )
                assert res.chunks == []
                assert res.same_key_claims == []

        tmp_engine.dispose()
    finally:
        with admin_engine.connect() as conn:
            conn.execute(
                text(
                    "SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE datname = :db AND pid <> pg_backend_pid()"
                ),
                {"db": tmp_db_name},
            )
            conn.execute(text(f'DROP DATABASE IF EXISTS "{tmp_db_name}"'))
        admin_engine.dispose()
