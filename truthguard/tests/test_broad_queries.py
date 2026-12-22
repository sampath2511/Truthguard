"""Tests for broad-question retrieval, cadence matching, meta demotion, and canonical ledger keys."""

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
from sqlalchemy import create_engine, select, text
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session

from truthguard.critic.config import CriticSettings, get_critic_settings
from truthguard.critic.critic import critique
from truthguard.ingestion.ingest import ingest_file
from truthguard.ledger.db import get_database_url
from truthguard.ledger.embeddings import embed
from truthguard.ledger.models import Claim, Document, DocumentChunk, SupersessionLink
from truthguard.retrieval.ledger_pull import ledger_pull
from truthguard.retrieval.query_analysis import (
    canonicalize_key_against_ledger,
    extract_cadence_buckets,
    extract_content_tokens,
    get_key_merge_min,
    is_structural_meta_predicate,
    key_merge_similarity,
    keys_are_canonical_siblings,
    normalize_attribute,
    resolve_canonical_key,
    singularize_token,
)
from truthguard.retrieval.retriever import retrieve
from truthguard.synthesis.schemas import AnswerClaim, DraftAnswer, EvidenceRecord
from truthguard.synthesis.synthesizer import synthesize


@pytest.fixture()
def broad_db() -> Session:
    """Create an isolated temporary Postgres database seeded with heterogeneous leave keys."""
    base_url = make_url(get_database_url())
    tmp_db_name = f"truthguard_broad_{uuid.uuid4().hex[:8]}"
    admin_url = base_url.set(database="postgres")
    test_url = base_url.set(database=tmp_db_name)

    admin_engine = create_engine(admin_url, isolation_level="AUTOCOMMIT")
    with admin_engine.connect() as conn:
        conn.execute(text(f'CREATE DATABASE "{tmp_db_name}"'))

    env = os.environ.copy()
    env["DATABASE_URL"] = test_url.render_as_string(hide_password=False)
    truthguard_dir = Path(__file__).resolve().parent.parent

    subprocess.run(
        [sys.executable, "-m", "alembic", "upgrade", "head"],
        cwd=str(truthguard_dir),
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )

    engine = create_engine(test_url)
    try:
        with Session(engine) as session:
            doc_p23 = Document(
                title="Leave Policy 2023",
                issuer="HR",
                doc_type="policy",
                issue_date=date(2023, 1, 1),
                effective_date=date(2023, 1, 1),
                content_hash="broad_p23",
                full_text="Leave Policy 2023",
            )
            doc_amd24 = Document(
                title="Leave Policy Amendment 2024",
                issuer="HR",
                doc_type="policy",
                issue_date=date(2024, 1, 15),
                effective_date=date(2024, 1, 15),
                content_hash="broad_amd24",
                full_text="Leave Policy Amendment 2024",
            )
            doc_faq24 = Document(
                title="HR FAQ 2024",
                issuer="HR",
                doc_type="faq",
                issue_date=date(2024, 6, 1),
                effective_date=date(2024, 6, 1),
                content_hash="broad_faq24",
                full_text="HR FAQ 2024",
            )
            doc_email24 = Document(
                title="HR Email: Annual Leave 2024",
                issuer="HR",
                doc_type="email",
                issue_date=date(2024, 3, 1),
                effective_date=date(2024, 3, 1),
                content_hash="broad_email24",
                full_text="HR Email 2024",
            )
            session.add_all([doc_p23, doc_amd24, doc_faq24, doc_email24])
            session.flush()

            specs = [
                # (doc, subject, predicate, value, unit, scope, tier, text)
                (
                    doc_amd24,
                    "full-time employee",
                    "annual_leave",
                    "24",
                    "days",
                    "full-time",
                    2,
                    "Every full-time employee is entitled to 24 days of paid annual leave per calendar year.",
                ),
                (
                    doc_p23,
                    "full-time employee",
                    "annual_leave_entitlement",
                    "20",
                    "days",
                    "full-time",
                    2,
                    "Every full-time employee is entitled to 20 days of paid annual leave per calendar year.",
                ),
                (
                    doc_faq24,
                    "Full-time employees",
                    "annual_leave",
                    "22",
                    "days",
                    "full-time",
                    4,
                    "Full-time employees get 22 days of annual leave per year.",
                ),
                (
                    doc_email24,
                    "full-time employees",
                    "annual_leave_allocation",
                    "25",
                    "days",
                    "full-time",
                    5,
                    "All full-time employees will get 25 days of annual leave as a one-time allocation for calendar year 2024.",
                ),
                (
                    doc_p23,
                    "full-time employee",
                    "sick_leave_entitlement",
                    "10",
                    "days",
                    "full-time",
                    2,
                    "Every full-time employee is entitled to 10 days of paid sick leave per calendar year.",
                ),
                (
                    doc_faq24,
                    "Employees",
                    "sick_leave",
                    "10",
                    "days",
                    None,
                    4,
                    "Employees get 10 days of paid sick leave per year.",
                ),
                (
                    doc_amd24,
                    "Female employees",
                    "maternity_leave",
                    "26",
                    "weeks",
                    "Female",
                    2,
                    "Female employees are entitled to 26 weeks of paid maternity leave.",
                ),
                (
                    doc_faq24,
                    "Maternity leave",
                    "leave_duration",
                    "26",
                    "weeks",
                    None,
                    4,
                    "Maternity leave is 26 weeks.",
                ),
                (
                    doc_p23,
                    "female employees",
                    "maternity_leave_entitlement",
                    "12",
                    "weeks",
                    "female",
                    2,
                    "Female employees are entitled to 12 weeks of paid maternity leave.",
                ),
                (
                    doc_p23,
                    "annual leave",
                    "advance_application_period",
                    "7",
                    "days",
                    None,
                    2,
                    "Annual leave must be applied for at least 7 days in advance.",
                ),
                (
                    doc_p23,
                    "sick leave",
                    "medical_certificate_requirement",
                    "2",
                    "days",
                    None,
                    2,
                    "A medical certificate is required for sick leave of more than 2 consecutive days.",
                ),
                # Structural meta-pointer claims that must not crowd out substantive answers
                (
                    doc_amd24,
                    "Clause 2.2 of the Leave Policy 2023",
                    "supersedes_clause",
                    "Clause 2.2",
                    None,
                    None,
                    2,
                    "Clause 2.2 of the Leave Policy 2023 is superseded.",
                ),
                (
                    doc_amd24,
                    "Leave Policy Amendment 2024",
                    "modifies_document",
                    "Leave Policy 2023",
                    None,
                    None,
                    2,
                    "This amendment modifies the Leave Policy 2023.",
                ),
            ]
            vecs = embed([s[7] for s in specs])
            claims: list[Claim] = []
            for (doc, sub, pred, val, unit, scope, tier, ctext), vec in zip(specs, vecs):
                chunk = DocumentChunk(
                    doc_id=doc.doc_id,
                    text=ctext,
                    start_char=0,
                    end_char=len(ctext),
                    page=1,
                    embedding=vec,
                )
                session.add(chunk)
                session.flush()
                cl = Claim(
                    doc_id=doc.doc_id,
                    chunk_id=chunk.chunk_id,
                    claim_text=ctext,
                    subject=sub,
                    predicate=pred,
                    value=val,
                    unit=unit,
                    scope=scope,
                    effective_from=doc.effective_date,
                    authority_tier=tier,
                    status="approved",
                    review_state="auto_accepted",
                    qualifiers={},
                    quote=ctext,
                    start_char=0,
                    end_char=len(ctext),
                    page=1,
                    verified=True,
                    needs_review=False,
                    embedding=vec,
                )
                session.add(cl)
                claims.append(cl)
            session.flush()

            # Explicitly link superseded 2023 policy rows -> 2024 Amendment
            session.add_all(
                [
                    SupersessionLink(
                        new_claim_id=claims[0].claim_id,
                        old_claim_id=claims[1].claim_id,
                        link_type="supersedes",
                        method="explicit",
                        confidence=0.95,
                    ),
                    SupersessionLink(
                        new_claim_id=claims[6].claim_id,
                        old_claim_id=claims[8].claim_id,
                        link_type="supersedes",
                        method="explicit",
                        confidence=0.95,
                    ),
                ]
            )
            session.commit()
            yield session
    finally:
        engine.dispose()
        with admin_engine.connect() as conn:
            conn.execute(
                text(
                    "SELECT pg_terminate_backend(pid) FROM pg_stat_activity "
                    "WHERE datname = :dbname AND pid <> pg_backend_pid()"
                ),
                {"dbname": tmp_db_name},
            )
            conn.execute(text(f'DROP DATABASE IF EXISTS "{tmp_db_name}"'))
        admin_engine.dispose()


def test_plural_and_cadence_normalization() -> None:
    """Morphological plurals ('leaves'->'leave') and temporal cadences ('per year'<->'per calendar year') align."""
    assert extract_content_tokens("leaves per year") == ["leave"]
    assert singularize_token("policies") == "policy"
    assert extract_content_tokens("company policies") == []
    assert extract_content_tokens("receipts") == ["receipt"]

    q_cad = extract_cadence_buckets("leaves per year")
    assert "recurring_year" in q_cad
    assert "recurring_year" in extract_cadence_buckets("24 days of paid annual leave per calendar year.")
    assert "recurring_year" in extract_cadence_buckets("10 days of paid sick leave per year.")
    assert "recurring_year" not in extract_cadence_buckets(
        "Annual leave must be applied for at least 7 days in advance."
    )
    assert not (q_cad & extract_cadence_buckets("A medical certificate is required for 2 consecutive days."))
    assert is_structural_meta_predicate("supersedes_clause")
    assert is_structural_meta_predicate("modifies_document")
    assert not is_structural_meta_predicate("annual_leave")


def test_canonical_key_siblings_and_ledger_pull(broad_db: Session) -> None:
    """Inconsistent same-topic keys across documents resolve as canonical siblings via ledger_pull."""
    assert keys_are_canonical_siblings(
        ("Maternity leave", "leave_duration"), ("Female employees", "maternity_leave")
    )
    assert keys_are_canonical_siblings(
        ("Maternity leave", "leave_duration"), ("female employees", "maternity_leave_entitlement")
    )
    assert keys_are_canonical_siblings(
        ("full-time employee", "annual_leave_entitlement"), ("full-time employees", "annual_leave_allocation")
    )
    assert keys_are_canonical_siblings(
        ("Employees", "sick_leave"), ("full-time employee", "sick_leave_entitlement")
    )
    assert not keys_are_canonical_siblings(
        ("full-time employee", "annual_leave"), ("Employees", "sick_leave")
    )

    pulled = ledger_pull([("Maternity leave", "leave_duration")], session=broad_db)
    pulled_vals = sorted((r.claim.value, r.doc_title) for r in pulled.claims)
    assert ("12", "Leave Policy 2023") in pulled_vals
    assert ("26", "HR FAQ 2024") in pulled_vals
    assert ("26", "Leave Policy Amendment 2024") in pulled_vals


def test_broad_query_leaves_per_year_and_unanswerable_guardrails(broad_db: Session) -> None:
    """Broad 'leaves per year' returns annual (24,20,22,25), sick (10), and maternity (26,12) while keeping unrelated queries empty."""
    res = retrieve("leaves per year", session=broad_db)
    assert not res.no_relevant_evidence

    mapped_attrs = {k.attribute for k in res.query_plan.candidate_keys}
    assert "annual_leave" in mapped_attrs
    assert "annual_leave_entitlement" in mapped_attrs
    assert "annual_leave_allocation" in mapped_attrs
    assert "sick_leave" in mapped_attrs
    assert "sick_leave_entitlement" in mapped_attrs
    assert "maternity_leave" in mapped_attrs
    assert "maternity_leave_entitlement" in mapped_attrs
    assert "leave_duration" in mapped_attrs
    assert "supersedes_clause" not in mapped_attrs
    assert "modifies_document" not in mapped_attrs

    returned_preds = {c.attribute for c in res.claims}
    assert "supersedes_clause" not in returned_preds
    assert "modifies_document" not in returned_preds

    annual_vals = {
        c.value for c in res.claims if "annual" in c.attribute and "accrual" not in c.attribute
    }
    assert {"24", "20", "22", "25"} <= annual_vals

    sick_vals = {c.value for c in res.claims if "sick" in c.attribute and c.unit == "days"}
    assert "10" in sick_vals

    maternity_vals = {
        c.value
        for c in res.claims
        if c.unit == "weeks" and ("maternity" in c.attribute or "maternity" in c.subject.lower())
    }
    assert {"26", "12"} <= maternity_vals

    # Unanswerable queries must continue returning zero relevant evidence.
    dress = retrieve("What is the company dress code?", session=broad_db)
    assert dress.no_relevant_evidence is True
    assert dress.claims == []

    paternity = retrieve("parental leave for fathers", session=broad_db)
    assert paternity.no_relevant_evidence is True
    assert paternity.claims == []


def test_synthesizer_preserves_all_broad_evidence_categories(broad_db: Session) -> None:
    """Synthesizer packages every retrieved category (annual, sick, maternity) and passes multi-topic drafts."""
    res = retrieve("leaves per year", session=broad_db)
    by_val = {f"{c.attribute}:{c.value}": c for c in res.claims}

    def _fake_synth_client() -> Any:
        # Build a valid response referencing aliases by reading the EVIDENCE DATA aliases in user prompt
        def _create(**kwargs: Any) -> Any:
            user_msg = kwargs["messages"][0]["content"]
            id_to_alias: dict[str, str] = {}
            for line in user_msg.splitlines():
                if line.startswith("[S"):
                    alias = line.split("]")[0].lstrip("[")
                    for key_tag, cl in by_val.items():
                        if repr(cl.claim_text) in line:
                            id_to_alias[key_tag] = alias

            payload = {
                "claims": [
                    {
                        "statement": "Every full-time employee is entitled to 24 days of paid annual leave per calendar year.",
                        "ledger_key": ["full-time employee", "annual_leave"],
                        "value": "24",
                        "unit": "days",
                        "kind": "fact",
                        "sources": [id_to_alias["annual_leave:24"]],
                    },
                    {
                        "statement": "Every full-time employee is entitled to 20 days of paid annual leave per calendar year under Leave Policy 2023.",
                        "ledger_key": ["full-time employee", "annual_leave_entitlement"],
                        "value": "20",
                        "unit": "days",
                        "kind": "conflict_note",
                        "sources": [id_to_alias["annual_leave_entitlement:20"]],
                    },
                    {
                        "statement": "Full-time employees get 22 days of annual leave per year.",
                        "ledger_key": ["Full-time employees", "annual_leave"],
                        "value": "22",
                        "unit": "days",
                        "kind": "conflict_note",
                        "sources": [id_to_alias["annual_leave:22"]],
                    },
                    {
                        "statement": "All full-time employees will get 25 days of annual leave as a one-time allocation for calendar year 2024.",
                        "ledger_key": ["full-time employees", "annual_leave_allocation"],
                        "value": "25",
                        "unit": "days",
                        "kind": "conflict_note",
                        "sources": [id_to_alias["annual_leave_allocation:25"]],
                    },
                    {
                        "statement": "Employees get 10 days of paid sick leave per year.",
                        "ledger_key": ["Employees", "sick_leave"],
                        "value": "10",
                        "unit": "days",
                        "kind": "fact",
                        "sources": [id_to_alias["sick_leave:10"]],
                    },
                    {
                        "statement": "Female employees are entitled to 26 weeks of paid maternity leave.",
                        "ledger_key": ["Female employees", "maternity_leave"],
                        "value": "26",
                        "unit": "weeks",
                        "kind": "fact",
                        "sources": [id_to_alias["maternity_leave:26"]],
                    },
                ]
            }
            return SimpleNamespace(
                content=[SimpleNamespace(text=json.dumps(payload))],
                model="fake-synth",
                usage=SimpleNamespace(input_tokens=10, output_tokens=10),
            )

        return SimpleNamespace(messages=SimpleNamespace(create=_create))

    draft = synthesize(res, round=1, client=_fake_synth_client(), use_cache=False)
    assert draft.status == "DRAFT"
    assert len(draft.claims) == 6
    vals = {c.value for c in draft.claims}
    assert {"24", "20", "22", "25", "10", "26"} <= vals


def test_ingestion_canonicalizes_equivalent_keys_across_documents(
    broad_db: Session, tmp_path: Path
) -> None:
    """Sequential document ingestion reuses existing canonical (subject, attribute) keys for the same topic."""
    f1 = tmp_path / "maternity_doc1.txt"
    f2 = tmp_path / "maternity_doc2.txt"
    f1.write_text("Maternity leave is 14 weeks for eligible staff.", encoding="utf-8")
    f2.write_text("Eligible female employees receive 28 weeks of maternity benefit.", encoding="utf-8")

    # Canonicalize directly against existing broad_db keys
    existing = [
        (str(r[0]), str(r[1]))
        for r in broad_db.execute(select(Claim.subject, Claim.predicate).distinct()).all()
    ]
    sub1, pred1 = canonicalize_key_against_ledger("Maternity leave", "leave_duration", existing)
    assert (sub1, pred1) in set(existing)

    # Sequential ingest_file unifies mismatched predicate wording onto Doc 1's key
    class _DualLLM:
        def __init__(self) -> None:
            def _create(**kwargs: Any) -> Any:
                prompt = kwargs["messages"][0]["content"]
                if "14 weeks" in prompt:
                    payload = {
                        "claims": [
                            {
                                "claim_text": "Paternity or parental bonus leave is 14 weeks.",
                                "subject": "Parent leave",
                                "predicate": "parent_leave_duration",
                                "value": "14",
                                "unit": "weeks",
                                "quote": "Maternity leave is 14 weeks for eligible staff.",
                                "qualifiers": {},
                                "supersedes_hint": None,
                            }
                        ]
                    }
                else:
                    payload = {
                        "claims": [
                            {
                                "claim_text": "Eligible parent leave allocation is 28 weeks.",
                                "subject": "Parent leave",
                                "predicate": "parent_leave_entitlement",
                                "value": "28",
                                "unit": "weeks",
                                "quote": "Eligible female employees receive 28 weeks of maternity benefit.",
                                "qualifiers": {},
                                "supersedes_hint": None,
                            }
                        ]
                    }
                return SimpleNamespace(
                    content=[SimpleNamespace(text=json.dumps(payload))],
                    model="fake-ingest",
                    usage=SimpleNamespace(input_tokens=5, output_tokens=5),
                )

            self.messages = SimpleNamespace(create=_create)

    rep1 = ingest_file(
        f1,
        meta={"title": "Parent Policy 1", "doc_type": "policy"},
        session=broad_db,
        llm_client=_DualLLM(),
        use_cache=False,
    )
    rep2 = ingest_file(
        f2,
        meta={"title": "Parent Policy 2", "doc_type": "faq"},
        session=broad_db,
        llm_client=_DualLLM(),
        use_cache=False,
    )
    assert rep1.verified == 1
    assert rep2.verified == 1

    persisted_rows = broad_db.execute(
        select(Claim.subject, Claim.predicate, Claim.raw_attribute, Claim.value)
        .join(Document, Claim.doc_id == Document.doc_id)
        .where(Document.title.in_(["Parent Policy 1", "Parent Policy 2"]))
    ).all()
    assert len(persisted_rows) == 2
    assert persisted_rows[0][:2] == persisted_rows[1][:2]
    assert persisted_rows[0][1] == "parent_leave"
    assert {r[2] for r in persisted_rows} == {"parent_leave_duration", "parent_leave_entitlement"}


def test_attribute_normalization_unit_guard_and_raw_attribute(
    broad_db: Session, tmp_path: Path
) -> None:
    """Attribute normalization merges variants, keeps sick/annual separate, guards units, & preserves raw_attribute."""
    assert normalize_attribute("annual_leave_entitlement") == "annual_leave"
    assert normalize_attribute("Annual Leave Allocation") == "annual_leave"
    assert normalize_attribute("carry_forward_days") == "carry_forward"

    merge_min = get_key_merge_min()
    s_same, _ = key_merge_similarity(
        ("full-time employee", "annual_leave"),
        ("full-time employee", "annual_leave_entitlement"),
        unit1="days",
        unit2="days",
    )
    assert s_same >= merge_min

    s_diff_topic, _ = key_merge_similarity(
        ("full-time employee", "annual_leave"),
        ("full-time employee", "sick_leave"),
        unit1="days",
        unit2="days",
    )
    assert s_diff_topic < merge_min

    s_diff_units, det_units = key_merge_similarity(
        ("Employees", "leave_duration"),
        ("Employees", "leave_duration"),
        unit1="days",
        unit2="weeks",
    )
    assert s_diff_units == 0.0
    assert det_units.get("veto") == "unit_mismatch"

    # Unit-guarded resolve_canonical_key keeps 'days' and 'weeks' separate even on identical raw attribute
    registry: dict[tuple[str, str], set[str]] = {("Employees", "leave"): {"day"}}
    sub_w, attr_w, sim_w = resolve_canonical_key("Employees", "leave_duration", "weeks", registry)
    assert sim_w is None
    assert (sub_w, attr_w) == ("Employees", "leave")

    # Verify ingestion preserves raw_attribute while canonicalizing predicate against existing keys
    doc_path = tmp_path / "extra_annual.txt"
    doc_path.write_text(
        "Every full-time employee gets 23 days of annual leave per calendar year.",
        encoding="utf-8",
    )
    fake_llm = SimpleNamespace(
        messages=SimpleNamespace(
            create=lambda **_: SimpleNamespace(
                content=[
                    SimpleNamespace(
                        text=json.dumps(
                            {
                                "claims": [
                                    {
                                        "claim_text": "Full-time employees get 23 days of annual leave per calendar year.",
                                        "subject": "full-time employee",
                                        "predicate": "annual_leave_entitlement",
                                        "value": "23",
                                        "unit": "days",
                                        "quote": "Every full-time employee gets 23 days of annual leave per calendar year.",
                                        "qualifiers": {},
                                        "supersedes_hint": None,
                                    }
                                ]
                            }
                        )
                    )
                ],
                model="fake",
            )
        )
    )
    rep = ingest_file(
        doc_path,
        meta={"title": "Annual Leave Supplemental", "doc_type": "faq"},
        session=broad_db,
        llm_client=fake_llm,
        use_cache=False,
    )
    assert rep.verified == 1
    row = broad_db.execute(
        select(Claim.subject, Claim.predicate, Claim.raw_attribute)
        .join(Document, Claim.doc_id == Document.doc_id)
        .where(Document.title == "Annual Leave Supplemental")
    ).one()
    assert row.predicate == "annual_leave"
    assert row.raw_attribute == "annual_leave_entitlement"


def test_critic_missed_conflict_after_normalization(
    broad_db: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    """After normalization, a Critic check on a 24-day-only draft detects 20, 22, and 25 on the same key."""
    from scripts.normalize_existing_keys import apply_merge_plan, compute_merge_plan

    plan, _ = compute_merge_plan(broad_db)
    apply_merge_plan(broad_db, plan)

    annual_rows = broad_db.execute(
        select(Claim, Document.title)
        .join(Document, Claim.doc_id == Document.doc_id)
        .where(Claim.value.in_(["20", "22", "24", "25"]))
    ).all()
    assert len(annual_rows) == 4
    distinct_keys = {(cl.subject, cl.predicate) for cl, _ in annual_rows}
    assert len(distinct_keys) == 1
    canon_key = next(iter(distinct_keys))
    assert {cl.raw_attribute for cl, _ in annual_rows} >= {"annual_leave_entitlement", "annual_leave_allocation"}

    cl_24, doc_24_title = next((cl, dt) for cl, dt in annual_rows if cl.value == "24")
    retrieval_res = retrieve(
        "How many days of annual leave does a full-time employee get?",
        as_of=date(2026, 6, 1),
        asker_scope="full-time",
        session=broad_db,
    )
    cid = str(cl_24.claim_id)
    draft = DraftAnswer(
        question="How many days of annual leave does a full-time employee get?",
        as_of=date(2026, 6, 1),
        asker_scope="full-time",
        round=1,
        status="DRAFT",
        claims=[
            AnswerClaim(
                answer_claim_id="a1",
                statement="Every full-time employee is entitled to 24 days of paid annual leave per calendar year.",
                ledger_key=canon_key,
                value="24",
                unit="days",
                kind="fact",
                source_ids=[cid],
            )
        ],
        evidence={
            cid: EvidenceRecord(
                claim_id=cid,
                text=cl_24.claim_text,
                subject=cl_24.subject,
                attribute=cl_24.predicate,
                value=cl_24.value,
                unit=cl_24.unit,
                scope=cl_24.scope,
                doc_title=doc_24_title,
                page=cl_24.page,
                quote=cl_24.quote,
                start_char=cl_24.start_char,
                end_char=cl_24.end_char,
                authority_tier=cl_24.authority_tier,
                status=cl_24.status,
                effective_from=cl_24.effective_from,
                effective_to=cl_24.effective_to,
                effective_window="2024-01-15 -> open",
            )
        },
        model="fake-model",
        provider="gemini",
    )

    monkeypatch.setenv("CRITIC_LLM_MODE", "off")
    cfg = get_critic_settings()
    report = critique(
        draft=draft,
        retrieval_result=retrieval_res,
        db_session=broad_db,
        round=1,
        settings=cfg,
    )
    missed = [f for f in report.findings if f.finding_type == "MISSED_CONFLICT"]
    assert len(missed) >= 1
    found_values = {c.value for c in report.conflict_set} | {
        str((f.detail or {}).get("value", "")) for f in missed
    }
    assert {"20", "22", "25"} <= found_values
