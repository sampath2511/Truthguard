"""Comprehensive offline deterministic tests for Step 5 TruthGuard Resolver (Authority Calculus)."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import uuid
from datetime import date, datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, func, select, text
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session

from truthguard.api.main import app, get_critic_client, get_synth_client
from truthguard.critic.schemas import CheckedAnswer, Finding
from truthguard.ledger.db import get_db
from truthguard.ledger.embeddings import embed
from truthguard.ledger.models import (
    Claim,
    Document,
    DocumentChunk,
    RejectedClaim,
    ResolverRun,
    SupersessionLink,
)
from truthguard.resolver import ResolvedAnswer, resolve
from truthguard.synthesis.schemas import AnswerClaim, DraftAnswer, EvidenceRecord


def _forbid_all_llms(monkeypatch: pytest.MonkeyPatch) -> None:
    """Assert that the Resolver never invokes any LLM path or SDK constructor."""

    def _boom(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Step 5 Resolver must NEVER call any LLM!")

    monkeypatch.setattr("truthguard.llm_provider.execute_llm_with_fallback", _boom)
    monkeypatch.setattr("truthguard.llm_provider.OpenRouterClientAdapter.__init__", _boom)
    monkeypatch.setattr("truthguard.llm_provider.GeminiClientAdapter.__init__", _boom)
    try:
        import anthropic

        monkeypatch.setattr(anthropic, "Anthropic", _boom)
    except Exception:
        pass
    try:
        from google import genai

        monkeypatch.setattr(genai, "Client", _boom)
    except Exception:
        pass


def _add_leave_fake_llm():
    def _create(**kwargs: Any) -> Any:
        msgs = kwargs.get("messages") or []
        user_txt = "\n".join(str(m.get("content", "")) for m in msgs if isinstance(m, dict))
        import re

        pat = re.compile(
            r"\[(S\d+)\]\s+doc='([^']+)'[^\n]*?key=\('([^']+)',\s*'([^']+)'\)\s*\|\s*value='([^']+)'\s*\|\s*unit='([^']*)'"
        )
        claims_out: list[dict[str, Any]] = []
        matches = pat.findall(user_txt)
        for sid, doc_title, subj, attr, val, unit in matches:
            if attr != "annual_leave":
                continue
            if "Amendment 2024" in doc_title:
                claims_out.append(
                    {
                        "statement": f"Under {doc_title}, full-time employees get {val} {unit} of annual leave.",
                        "ledger_key": [subj, attr],
                        "value": val,
                        "unit": unit or None,
                        "kind": "fact",
                        "sources": [sid],
                    }
                )
            elif "FAQ" in doc_title or "Email" in doc_title or "Policy 2023" in doc_title:
                claims_out.append(
                    {
                        "statement": f"{doc_title} states {val} {unit} of annual leave.",
                        "ledger_key": [subj, attr],
                        "value": val,
                        "unit": unit or None,
                        "kind": "conflict_note",
                        "sources": [sid],
                    }
                )
        if not claims_out:
            claims_out.append(
                {
                    "statement": "Every full-time employee gets 24 days of annual leave.",
                    "ledger_key": ["full-time employee", "annual_leave"],
                    "value": "24",
                    "unit": "days",
                    "kind": "fact",
                    "sources": ["S1"],
                }
            )
        return SimpleNamespace(content=[SimpleNamespace(text=json.dumps({"claims": claims_out}))])

    return SimpleNamespace(messages=SimpleNamespace(create=_create))


def _ev(cl: Claim, doc: Document) -> EvidenceRecord:
    eff = "open-ended"
    if cl.effective_from or cl.effective_to:
        eff = f"{cl.effective_from.isoformat() if cl.effective_from else 'open'} -> {cl.effective_to.isoformat() if cl.effective_to else 'open'}"
    return EvidenceRecord(
        claim_id=str(cl.claim_id),
        text=cl.claim_text,
        subject=cl.subject,
        attribute=cl.predicate,
        value=cl.value,
        unit=cl.unit,
        scope=cl.scope,
        doc_title=doc.title,
        page=cl.page,
        quote=cl.quote,
        start_char=cl.start_char,
        end_char=cl.end_char,
        authority_tier=cl.authority_tier,
        status=cl.status,
        effective_from=cl.effective_from,
        effective_to=cl.effective_to,
        effective_window=eff,
    )


def _draft_for(
    question: str,
    keys: list[tuple[str, str]],
    claims_map: dict[str, tuple[Claim, Document]],
    *,
    as_of: date = date(2026, 12, 8),
    asker_scope: str | None = None,
    status: str = "DRAFT",
    first_tag: str | None = None,
) -> CheckedAnswer:
    answer_claims: list[AnswerClaim] = []
    evidence: dict[str, EvidenceRecord] = {}

    if status == "DRAFT":
        tags = [first_tag] if first_tag else []
        if not tags:
            for k in keys:
                for tag, (cl, _doc) in claims_map.items():
                    if (cl.subject.lower(), cl.predicate.lower()) == (k[0].lower(), k[1].lower()):
                        tags.append(tag)
                        break
        for idx, tag in enumerate(tags, start=1):
            cl, doc = claims_map[tag]
            cid = str(cl.claim_id)
            evidence[cid] = _ev(cl, doc)
            answer_claims.append(
                AnswerClaim(
                    answer_claim_id=f"a{idx}",
                    statement=cl.claim_text,
                    ledger_key=(cl.subject, cl.predicate),
                    value=cl.value,
                    unit=cl.unit,
                    kind="fact",
                    source_ids=[cid],
                )
            )

    draft = DraftAnswer(
        question=question,
        as_of=as_of,
        asker_scope=asker_scope,
        round=1,
        status=status,  # type: ignore[arg-type]
        claims=answer_claims,
        abstain_reason="No relevant evidence." if status == "NO_EVIDENCE" else None,
        evidence=evidence,
        model="fake-model",
        provider="fake",
        created_at=datetime.now(timezone.utc),
    )
    ca_status = "NO_EVIDENCE" if status == "NO_EVIDENCE" else "CLEAN"
    return CheckedAnswer(
        question=question,
        as_of=as_of,
        asker_scope=asker_scope,
        final_draft=draft,
        status=ca_status,  # type: ignore[arg-type]
        query_plan_keys=keys,
    )


def _seed_resolver_corpus(session: Session) -> dict[str, tuple[Claim, Document]]:
    """Seed an isolated Postgres ledger covering all Step 5 Authority Calculus scenarios."""
    records: dict[str, tuple[Claim, Document]] = {}
    doc_tiers: dict[uuid.UUID, int] = {}
    all_docs: list[Document] = []
    pending_claims: list[Claim] = []

    def _add_doc(
        title: str,
        doc_type: str,
        tier: int,
        issue_dt: date | None,
        eff_dt: date | None,
        text_body: str,
    ) -> Document:
        h = hashlib.sha256(f"{title}:{uuid.uuid4()}".encode()).hexdigest()
        doc = Document(
            doc_id=uuid.uuid4(),
            title=title,
            issuer="Nexora",
            doc_type=doc_type,
            issue_date=issue_dt,
            effective_date=eff_dt,
            content_hash=h,
            full_text=text_body,
        )
        session.add(doc)
        session.flush()
        doc_tiers[doc.doc_id] = tier
        all_docs.append(doc)
        return doc

    def _add_claim(
        tag: str,
        doc: Document,
        *,
        subject: str,
        predicate: str,
        value: str,
        unit: str | None = None,
        scope: str | None = None,
        tier: int | None = None,
        eff_from: date | None = None,
        eff_to: date | None = None,
        status: str = "approved",
        review_state: str = "auto_accepted",
        text_val: str | None = None,
    ) -> Claim:
        quote = text_val or f"{subject} {predicate}: {value} {unit or ''}".strip()
        if quote not in doc.full_text:
            doc.full_text = f"{doc.full_text}\n{quote}" if doc.full_text else quote
        start_idx = doc.full_text.index(quote)
        cl = Claim(
            claim_id=uuid.uuid4(),
            doc_id=doc.doc_id,
            chunk_id=None,
            claim_text=quote,
            subject=subject,
            predicate=predicate,
            raw_attribute=predicate,
            value=value,
            unit=unit,
            scope=scope,
            authority_tier=doc_tiers[doc.doc_id] if tier is None else tier,
            effective_from=eff_from,
            effective_to=eff_to,
            status=status,
            review_state=review_state,
            quote=quote,
            start_char=start_idx,
            end_char=start_idx + len(quote),
            page=1,
        )
        session.add(cl)
        session.flush()
        pending_claims.append(cl)
        records[tag] = (cl, doc)
        return cl

    # 1. Annual leave (explicit supersession 24 -> 20, FAQ 22, Email 25, lower-tier bogus link)
    d_p23 = _add_doc("Leave Policy 2023", "policy", 2, date(2023, 1, 10), date(2023, 2, 1), "leave 2023")
    c_20 = _add_claim(
        "leave_20",
        d_p23,
        subject="full-time employee",
        predicate="annual_leave",
        value="20",
        unit="days",
        scope="full-time",
        eff_from=date(2023, 2, 1),
        text_val="Every full-time employee is entitled to 20 days of paid annual leave per calendar year.",
    )
    d_a24 = _add_doc("Leave Policy Amendment 2024", "amendment", 2, date(2024, 4, 1), date(2024, 5, 1), "leave 2024")
    c_24 = _add_claim(
        "leave_24",
        d_a24,
        subject="full-time employee",
        predicate="annual_leave",
        value="24",
        unit="days",
        scope="full-time",
        eff_from=date(2024, 5, 1),
        text_val="Every full-time employee is entitled to 24 days of paid annual leave per calendar year.",
    )
    d_faq = _add_doc("HR FAQ 2024", "faq", 4, date(2024, 6, 15), None, "faq")
    c_22 = _add_claim(
        "leave_22",
        d_faq,
        subject="full-time employee",
        predicate="annual_leave",
        value="22",
        unit="days",
        scope="full-time",
        text_val="Full-time employees get 22 days of paid annual leave per calendar year.",
    )
    d_email = _add_doc("HR Email: Annual Leave 2024", "email", 5, date(2024, 8, 2), None, "email")
    c_25 = _add_claim(
        "leave_25",
        d_email,
        subject="full-time employee",
        predicate="annual_leave",
        value="25",
        unit="days",
        scope="full-time",
        text_val="Full-time employees now receive 25 days of annual leave per calendar year.",
    )
    session.add(
        SupersessionLink(
            new_claim_id=c_24.claim_id,
            old_claim_id=c_20.claim_id,
            link_type="supersedes",
            method="explicit",
            confidence=0.95,
        )
    )
    # Tier 5 email illegally tries to explicitly supersede Tier 2 Amendment!
    session.add(
        SupersessionLink(
            new_claim_id=c_25.claim_id,
            old_claim_id=c_24.claim_id,
            link_type="supersedes",
            method="explicit",
            confidence=0.90,
        )
    )

    # 2. Maternity leave (corroborating FAQ 26 + Amendment 26 superseding Policy 12)
    c_mat_12 = _add_claim(
        "mat_12",
        d_p23,
        subject="female employee",
        predicate="maternity_leave",
        value="12",
        unit="weeks",
        scope="female",
        eff_from=date(2023, 2, 1),
    )
    c_mat_26_pol = _add_claim(
        "mat_26_pol",
        d_a24,
        subject="female employee",
        predicate="maternity_leave",
        value="26",
        unit="weeks",
        scope="Female",
        eff_from=date(2024, 5, 1),
    )
    _add_claim(
        "mat_26_faq",
        d_faq,
        subject="female employee",
        predicate="maternity_leave",
        value="26",
        unit="weeks",
        scope=None,
    )
    session.add(
        SupersessionLink(
            new_claim_id=c_mat_26_pol.claim_id,
            old_claim_id=c_mat_12.claim_id,
            link_type="supersedes",
            method="explicit",
            confidence=0.95,
        )
    )

    # 3. Daily meal allowance (Policy Tier 2 1500 vs newer Notice Tier 3 1800)
    d_tr24 = _add_doc("Travel Policy 2024", "policy", 2, date(2024, 2, 1), date(2024, 3, 1), "travel")
    _add_claim(
        "meal_1500",
        d_tr24,
        subject="domestic travel",
        predicate="daily_meal_allowance",
        value="1500",
        unit="Rs",
        scope=None,
        eff_from=date(2024, 3, 1),
    )
    d_notice25 = _add_doc("Travel Allowance Rates FY 2025-26", "manual", 3, date(2025, 6, 15), date(2025, 7, 1), "notice")
    _add_claim(
        "meal_1800",
        d_notice25,
        subject="domestic travel",
        predicate="daily_meal_allowance",
        value="1800",
        unit="Rs",
        scope="domestic travel",
        eff_from=date(2025, 7, 1),
    )

    # 4. Hotel limit (multi-scope: metro cities vs other cities)
    _add_claim(
        "hotel_metro",
        d_tr24,
        subject="hotel limit",
        predicate="hotel",
        value="6000",
        unit="Rs",
        scope="metro cities",
        eff_from=date(2024, 3, 1),
    )
    _add_claim(
        "hotel_other",
        d_tr24,
        subject="hotel limit",
        predicate="hotel",
        value="4000",
        unit="Rs",
        scope="other cities",
        eff_from=date(2024, 3, 1),
    )

    # 5. Core hours (pending review -> NOT_APPROVED)
    d_rw23 = _add_doc("Remote Work Policy 2023", "policy", 2, date(2023, 3, 15), date(2023, 4, 1), "rw23")
    d_rw25 = _add_doc("Remote Work Policy 2025", "policy", 2, date(2025, 2, 15), date(2025, 3, 1), "rw25")
    _add_claim(
        "core_pending_1",
        d_rw23,
        subject="working hour",
        predicate="core_hour",
        value="11:00 to 16:00 IST",
        unit="IST",
        eff_from=date(2023, 4, 1),
        review_state="pending",
    )
    _add_claim(
        "core_pending_2",
        d_rw25,
        subject="working hour",
        predicate="core_hour",
        value="10:00 to 15:00 IST",
        unit="IST",
        eff_from=date(2025, 3, 1),
        review_state="pending",
    )

    # 6. Cross-key WFH supersession + role scopes
    c_wfh_old = _add_claim(
        "wfh_2",
        d_rw23,
        subject="Employees",
        predicate="work_from_home",
        value="2 days per week",
        unit="days/week",
        eff_from=date(2023, 4, 1),
    )
    c_wfh_ft = _add_claim(
        "wfh_3_ft",
        d_rw25,
        subject="Full-time employees with more than 6 months of service",
        predicate="remote_work_allowance",
        value="3 days per week",
        unit="days/week",
        scope="full-time",
        eff_from=date(2025, 3, 1),
    )
    _add_claim(
        "wfh_1_prob",
        d_rw25,
        subject="Employees on probation",
        predicate="remote_work_allowance",
        value="1 day per week",
        unit="days/week",
        scope="probation",
        eff_from=date(2025, 3, 1),
    )
    session.add(
        SupersessionLink(
            new_claim_id=c_wfh_ft.claim_id,
            old_claim_id=c_wfh_old.claim_id,
            link_type="supersedes",
            method="explicit",
            confidence=0.95,
        )
    )

    # 7. Draft, withdrawn, expired
    d_sec24 = _add_doc("InfoSec Policy 2024", "policy", 2, date(2024, 9, 1), date(2024, 10, 1), "sec24")
    d_sec_draft = _add_doc("Draft InfoSec Policy v2", "policy", 2, date(2025, 11, 1), None, "sec_draft")
    _add_claim(
        "pw_12",
        d_sec24,
        subject="password",
        predicate="minimum_length",
        value="12",
        unit="characters",
        eff_from=date(2024, 10, 1),
        status="approved",
    )
    _add_claim(
        "pw_14_draft",
        d_sec_draft,
        subject="password",
        predicate="minimum_length",
        value="14",
        unit="characters",
        status="draft",
    )
    _add_claim(
        "pw_8_withdrawn",
        d_sec24,
        subject="password",
        predicate="minimum_length",
        value="8",
        unit="characters",
        status="withdrawn",
    )
    _add_claim(
        "pw_10_expired",
        d_sec24,
        subject="password",
        predicate="minimum_length",
        value="10",
        unit="characters",
        eff_from=date(2020, 1, 1),
        eff_to=date(2024, 9, 30),
        status="approved",
    )

    # 8. Same-tier recency vs same-tier same-date conflict
    d_rec_old = _add_doc("Expense Guide 2023", "policy", 2, date(2023, 1, 1), date(2023, 1, 15), "rec_old")
    d_rec_new = _add_doc("Expense Guide 2025", "policy", 2, date(2025, 1, 1), date(2025, 1, 15), "rec_new")
    _add_claim(
        "per_diem_old",
        d_rec_old,
        subject="per diem",
        predicate="rate",
        value="800",
        unit="Rs",
        eff_from=date(2023, 1, 15),
    )
    _add_claim(
        "per_diem_new",
        d_rec_new,
        subject="per diem",
        predicate="rate",
        value="1200",
        unit="Rs",
        eff_from=date(2025, 1, 15),
    )

    d_tie_a = _add_doc("Ops Handbook A", "policy", 2, date(2024, 6, 1), date(2024, 6, 1), "tie_a")
    d_tie_b = _add_doc("Ops Handbook B", "policy", 2, date(2024, 6, 1), date(2024, 6, 1), "tie_b")
    _add_claim(
        "tie_claim_a",
        d_tie_a,
        subject="reimbursement approval",
        predicate="sla_days",
        value="5",
        unit="days",
        eff_from=date(2024, 6, 1),
    )
    _add_claim(
        "tie_claim_b",
        d_tie_b,
        subject="reimbursement approval",
        predicate="sla_days",
        value="10",
        unit="days",
        eff_from=date(2024, 6, 1),
    )

    # 9. Supersession chain A -> B -> C (chain resolves to A)
    d_ch_c = _add_doc("Bonus Policy v1", "policy", 2, date(2021, 1, 1), date(2021, 1, 1), "ch_c")
    d_ch_b = _add_doc("Bonus Policy v2", "policy", 2, date(2022, 1, 1), date(2022, 1, 1), "ch_b")
    d_ch_a = _add_doc("Bonus Policy v3", "policy", 2, date(2024, 1, 1), date(2024, 1, 1), "ch_a")
    c_ch_c = _add_claim("chain_c", d_ch_c, subject="bonus cap", predicate="percentage", value="10", unit="%", eff_from=date(2021, 1, 1))
    c_ch_b = _add_claim("chain_b", d_ch_b, subject="bonus cap", predicate="percentage", value="15", unit="%", eff_from=date(2022, 1, 1))
    c_ch_a = _add_claim("chain_a", d_ch_a, subject="bonus cap", predicate="percentage", value="20", unit="%", eff_from=date(2024, 1, 1))
    session.add_all([
        SupersessionLink(new_claim_id=c_ch_b.claim_id, old_claim_id=c_ch_c.claim_id, link_type="supersedes", method="explicit", confidence=0.95),
        SupersessionLink(new_claim_id=c_ch_a.claim_id, old_claim_id=c_ch_b.claim_id, link_type="supersedes", method="explicit", confidence=0.95),
    ])

    # 10. Supersession cycle X -> Y -> X
    c_cyc_x = _add_claim("cycle_x", d_tie_a, subject="audit cycle", predicate="months", value="6", unit="months", eff_from=date(2024, 1, 1))
    c_cyc_y = _add_claim("cycle_y", d_tie_b, subject="audit cycle", predicate="months", value="12", unit="months", eff_from=date(2024, 1, 1))
    session.add_all([
        SupersessionLink(new_claim_id=c_cyc_x.claim_id, old_claim_id=c_cyc_y.claim_id, link_type="supersedes", method="explicit", confidence=0.95),
        SupersessionLink(new_claim_id=c_cyc_y.claim_id, old_claim_id=c_cyc_x.claim_id, link_type="supersedes", method="explicit", confidence=0.95),
    ])

    # 11. Low-confidence implicit_conflict link (0.65 < 0.8 threshold)
    c_imp_low = _add_claim("imp_old_policy", d_rec_old, subject="cab cap", predicate="daily_limit", value="500", unit="Rs", tier=2, eff_from=date(2023, 1, 15))
    c_imp_high_conf_candidate = _add_claim("imp_faq", d_faq, subject="cab cap", predicate="daily_limit", value="700", unit="Rs", tier=2, eff_from=date(2024, 6, 15))
    # Notice: make c_imp_high_conf_candidate tie or check via manual explicit vs implicit:
    # Let's test low-conf implicit edge pointing old <- new when conf=0.65 (below 0.8):
    # Even if old has higher authority tier 2 and new has tier 2 same date, conf=0.65 implicit is ignored.
    d_imp_1 = _add_doc("Parking Rule 2024", "policy", 2, date(2024, 3, 1), date(2024, 3, 1), "park1")
    d_imp_2 = _add_doc("Parking Memo 2024", "policy", 2, date(2024, 3, 1), date(2024, 3, 1), "park2")
    c_pk1 = _add_claim("park_1", d_imp_1, subject="parking fee", predicate="monthly", value="300", unit="Rs", eff_from=date(2024, 3, 1))
    c_pk2 = _add_claim("park_2", d_imp_2, subject="parking fee", predicate="monthly", value="500", unit="Rs", eff_from=date(2024, 3, 1))
    session.add(
        SupersessionLink(
            new_claim_id=c_pk2.claim_id,
            old_claim_id=c_pk1.claim_id,
            link_type="supersedes",
            method="implicit_conflict",
            confidence=0.65,
        )
    )

    doc_vecs = embed([d.full_text for d in all_docs])
    doc_chunks: dict[uuid.UUID, DocumentChunk] = {}
    for d, vec in zip(all_docs, doc_vecs):
        ch = DocumentChunk(
            doc_id=d.doc_id,
            text=d.full_text,
            start_char=0,
            end_char=len(d.full_text),
            page=1,
            section_title=d.title,
            embedding=vec,
        )
        session.add(ch)
        session.flush()
        doc_chunks[d.doc_id] = ch

    claim_vecs = embed([c.claim_text for c in pending_claims])
    for cl, vec in zip(pending_claims, claim_vecs):
        cl.chunk_id = doc_chunks[cl.doc_id].chunk_id
        cl.embedding = vec

    session.commit()
    return records


@pytest.fixture(autouse=True)
def _forbid_llms_autouse(monkeypatch: pytest.MonkeyPatch):
    _forbid_all_llms(monkeypatch)


@pytest.fixture(scope="module")
def resolver_db():
    """Provide an isolated temp Postgres database upgraded through 0005 with Resolver corpus."""
    from truthguard.ledger.db import get_database_url

    base_url = make_url(get_database_url())
    tmp_db_name = f"truthguard_resolver_{uuid.uuid4().hex[:8]}"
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

    tmp_engine = create_engine(test_url)
    try:
        with Session(tmp_engine) as session:
            recs = _seed_resolver_corpus(session)
            yield session, recs
    finally:
        tmp_engine.dispose()
        with admin_engine.connect() as conn:
            conn.execute(
                text(
                    "SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE datname = :db AND pid <> pg_backend_pid()"
                ),
                {"db": tmp_db_name},
            )
            conn.execute(text(f'DROP DATABASE IF EXISTS "{tmp_db_name}"'))
        admin_engine.dispose()


def _snapshot_ledger_state(session: Session) -> dict[str, Any]:
    """Capture row counts and deterministic value hashes across all core ledger tables."""
    docs = session.execute(select(Document).order_by(Document.doc_id)).scalars().all()
    claims = session.execute(select(Claim).order_by(Claim.claim_id)).scalars().all()
    links = session.execute(select(SupersessionLink).order_by(SupersessionLink.id)).scalars().all()
    chunks = session.execute(select(func.count(DocumentChunk.chunk_id))).scalar_one()
    rejected = session.execute(select(func.count(RejectedClaim.id))).scalar_one()
    digest = hashlib.sha256(
        json.dumps(
            {
                "docs": [(str(d.doc_id), d.title, d.doc_type) for d in docs],
                "claims": [
                    (str(c.claim_id), c.value, c.unit, c.status, c.review_state, c.authority_tier)
                    for c in claims
                ],
                "links": [(str(l.id), l.link_type, l.confidence) for l in links],
            },
            sort_keys=True,
        ).encode()
    ).hexdigest()
    return {
        "docs": len(docs),
        "claims": len(claims),
        "links": len(links),
        "chunks": int(chunks),
        "rejected": int(rejected),
        "digest": digest,
    }


def test_explicit_supersession_and_disagreeing_lower_tiers(resolver_db) -> None:
    session, recs = resolver_db
    ca = _draft_for(
        "What is the annual leave entitlement?",
        [("full-time employee", "annual_leave")],
        recs,
        first_tag="leave_20",  # even if draft cites loser, Resolver pulls directly from DB!
    )
    ans = resolve(ca, db_session=session)
    assert ans.overall_status == "RESOLVED"
    assert len(ans.final_claims) == 1
    fc = ans.final_claims[0]
    assert fc.value == "24"
    assert fc.doc_title == "Leave Policy Amendment 2024"

    res = ans.resolutions[0]
    assert res.outcome == "RESOLVED"
    assert [s.rule for s in res.rule_trail] == ["STATUS", "DATE", "SCOPE", "SUPERSESSION", "AUTHORITY", "RECENCY"]

    elim_by_val = {e.value: e for e in res.eliminated}
    assert elim_by_val["20"].reason_code == "SUPERSEDED"
    assert elim_by_val["20"].beaten_by == str(recs["leave_24"][0].claim_id)
    assert elim_by_val["22"].reason_code == "LOWER_AUTHORITY"
    assert elim_by_val["25"].reason_code == "LOWER_AUTHORITY"

    disagree_vals = {d.candidate.value: d for d in res.disagreeing_lower_tier}
    assert "22" in disagree_vals
    assert "25" in disagree_vals
    assert "Disagrees with the official source" in disagree_vals["25"].reason


def test_date_window_time_travel_and_expired_claim(resolver_db) -> None:
    session, recs = resolver_db
    # Before 2024-05-01 amendment takes effect -> 20 days wins
    ca_before = _draft_for(
        "annual leave as of 2024-04-15",
        [("full-time employee", "annual_leave")],
        recs,
        as_of=date(2024, 4, 15),
    )
    ans_before = resolve(ca_before, db_session=session, as_of=date(2024, 4, 15))
    assert ans_before.overall_status == "RESOLVED"
    assert ans_before.final_claims[0].value == "20"
    elim_before = {e.value: e for e in ans_before.resolutions[0].eliminated}
    assert elim_before["24"].reason_code == "NOT_YET_IN_FORCE"

    # After 2024-05-01 -> 24 days wins
    ans_after = resolve(ca_before, db_session=session, as_of=date(2024, 5, 1))
    assert ans_after.final_claims[0].value == "24"

    # Expired + Draft + Withdrawn excluded from password policy
    ca_pw = _draft_for("minimum password length", [("password", "minimum_length")], recs)
    ans_pw = resolve(ca_pw, db_session=session)
    assert ans_pw.overall_status == "RESOLVED"
    assert ans_pw.final_claims[0].value == "12"
    pw_elims = {e.value: e for e in ans_pw.resolutions[0].eliminated}
    assert pw_elims["14"].reason_code == "NOT_APPROVED"
    assert pw_elims["8"].reason_code == "NOT_APPROVED"
    assert pw_elims["10"].reason_code == "EXPIRED"


def test_authority_outranks_newer_lower_tier_and_pending_review(resolver_db) -> None:
    session, recs = resolver_db
    ca_meal = _draft_for("daily meal allowance", [("domestic travel", "daily_meal_allowance")], recs)
    ans_meal = resolve(ca_meal, db_session=session)
    assert ans_meal.overall_status == "RESOLVED"
    assert ans_meal.final_claims[0].value == "1500"
    assert ans_meal.resolutions[0].eliminated[0].reason_code == "LOWER_AUTHORITY"
    assert "Disagrees with the official source" in ans_meal.resolutions[0].disagreeing_lower_tier[0].reason

    # Core working hours: both approved policies still have review_state='pending'
    ca_core = _draft_for("core hours", [("working hour", "core_hour")], recs)
    ans_core = resolve(ca_core, db_session=session)
    assert ans_core.overall_status == "NEEDS_REVIEW"
    assert ans_core.resolutions[0].outcome == "NO_APPLICABLE_CLAIM"
    assert all(e.reason_code == "NOT_APPROVED" for e in ans_core.resolutions[0].eliminated)


def test_same_tier_recency_and_same_date_tie(resolver_db) -> None:
    session, recs = resolver_db
    ca_rec = _draft_for("per diem rate", [("per diem", "rate")], recs)
    ans_rec = resolve(ca_rec, db_session=session)
    assert ans_rec.overall_status == "RESOLVED"
    assert ans_rec.final_claims[0].value == "1200"
    assert ans_rec.resolutions[0].eliminated[0].reason_code == "OLDER_SAME_TIER"

    ca_tie = _draft_for("reimbursement sla", [("reimbursement approval", "sla_days")], recs)
    ans_tie = resolve(ca_tie, db_session=session)
    assert ans_tie.overall_status == "NEEDS_REVIEW"
    res_tie = ans_tie.resolutions[0]
    assert res_tie.outcome == "NEEDS_REVIEW"
    assert res_tie.needs_review_reason == "SAME_TIER_SAME_DATE_CONFLICT"
    assert {c.value for c in res_tie.remaining_candidates} == {"5", "10"}


def test_scope_filtering_ambiguity_and_cross_key_wfh(resolver_db) -> None:
    session, recs = resolver_db
    # Unspecified scope for hotel limit -> SCOPE_UNRESOLVED with scope options
    ca_hotel = _draft_for("hotel limit", [("hotel limit", "hotel")], recs)
    ans_unscoped = resolve(ca_hotel, db_session=session)
    assert ans_unscoped.overall_status == "NEEDS_REVIEW"
    assert ans_unscoped.resolutions[0].outcome == "SCOPE_UNRESOLVED"
    assert ans_unscoped.resolutions[0].scope_options == ["metro cities", "other cities"]

    # Resolved when asker_scope is supplied
    ans_metro = resolve(ca_hotel, db_session=session, asker_scope="metro cities")
    assert ans_metro.overall_status == "RESOLVED"
    assert ans_metro.final_claims[0].value == "6000"
    assert ans_metro.resolutions[0].eliminated[0].reason_code == "SCOPE_MISMATCH"

    # Cross-key WFH supersession: 3 days/wk supersedes 2 days/wk today, but NOT on 2024-06-01!
    ca_wfh = _draft_for(
        "WFH days per week",
        [
            ("Full-time employees with more than 6 months of service", "remote_work_allowance"),
            ("Employees on probation", "remote_work_allowance"),
            ("Employees", "work_from_home"),
        ],
        recs,
        first_tag="wfh_3_ft",
    )
    ans_wfh_now = resolve(ca_wfh, db_session=session, as_of=date(2026, 12, 8))
    assert ans_wfh_now.overall_status == "RESOLVED"
    wfh_vals = {fc.value for fc in ans_wfh_now.final_claims}
    assert wfh_vals == {"3 days per week", "1 day per week"}
    wfh_old_res = [r for r in ans_wfh_now.resolutions if r.ledger_key[1] == "work_from_home"][0]
    assert wfh_old_res.outcome == "NO_APPLICABLE_CLAIM"
    assert wfh_old_res.eliminated[0].reason_code == "SUPERSEDED"

    # As of 2024-06-01 before Policy 2025 took effect -> 2 days per week applies!
    ans_wfh_2024 = resolve(ca_wfh, db_session=session, as_of=date(2024, 6, 1))
    assert ans_wfh_2024.final_claims[0].value == "2 days per week"

    # Probation filter returns 1 day per week, hiding full-time only claim
    ans_wfh_prob = resolve(ca_wfh, db_session=session, as_of=date(2026, 12, 8), asker_scope="probation")
    assert ans_wfh_prob.overall_status == "RESOLVED"
    assert [fc.value for fc in ans_wfh_prob.final_claims] == ["1 day per week"]


def test_chains_cycles_corroboration_and_implicit_confidence(resolver_db, monkeypatch: pytest.MonkeyPatch) -> None:
    session, recs = resolver_db

    # A -> B -> C resolves to A (20%)
    ca_ch = _draft_for("bonus cap", [("bonus cap", "percentage")], recs)
    ans_ch = resolve(ca_ch, db_session=session)
    assert ans_ch.overall_status == "RESOLVED"
    assert ans_ch.final_claims[0].value == "20"
    assert {e.value for e in ans_ch.resolutions[0].eliminated} == {"15", "10"}

    # X -> Y -> X cycle halts with NEEDS_REVIEW (SUPERSESSION_CYCLE)
    ca_cyc = _draft_for("audit cycle", [("audit cycle", "months")], recs)
    ans_cyc = resolve(ca_cyc, db_session=session)
    assert ans_cyc.overall_status == "NEEDS_REVIEW"
    assert ans_cyc.resolutions[0].needs_review_reason == "SUPERSESSION_CYCLE"

    # Corroborating lower tier (FAQ 26 weeks matches Amendment 26 weeks -> corroborating, not disagreeing!)
    ca_mat = _draft_for("maternity leave", [("female employee", "maternity_leave")], recs)
    ans_mat = resolve(ca_mat, db_session=session)
    assert ans_mat.overall_status == "RESOLVED"
    assert ans_mat.final_claims[0].value == "26"
    mat_res = ans_mat.resolutions[0]
    assert len(mat_res.corroborating) == 1
    assert mat_res.corroborating[0].doc_title == "HR FAQ 2024"
    assert mat_res.disagreeing_lower_tier == []

    # Implicit link with 0.65 < default 0.80 is ignored and noted; tie goes to NEEDS_REVIEW
    ca_imp = _draft_for("parking fee", [("parking fee", "monthly")], recs)
    ans_imp_low = resolve(ca_imp, db_session=session)
    sup_step = [s for s in ans_imp_low.resolutions[0].rule_trail if s.rule == "SUPERSESSION"][0]
    assert "SUPERSESSION_MIN_CONFIDENCE" in sup_step.note
    assert ans_imp_low.overall_status == "NEEDS_REVIEW"

    # Lowering threshold to 0.50 activates the implicit link cleanly
    monkeypatch.setenv("SUPERSESSION_MIN_CONFIDENCE", "0.5")
    ans_imp_ok = resolve(ca_imp, db_session=session)
    assert ans_imp_ok.overall_status == "RESOLVED"
    assert ans_imp_ok.final_claims[0].value == "500"


def test_critic_integration_determinism_and_no_ledger_mutation(resolver_db) -> None:
    session, recs = resolver_db
    before = _snapshot_ledger_state(session)

    # 1. CheckedAnswer NO_EVIDENCE -> NO_EVIDENCE immediately
    ca_empty = _draft_for("dress code", [], recs, status="NO_EVIDENCE")
    ans_empty = resolve(ca_empty, db_session=session)
    assert ans_empty.overall_status == "NO_EVIDENCE"
    assert ans_empty.final_claims == []

    # 2. CheckedAnswer UNRESOLVED caps overall_status at PARTIAL and preserves findings
    ca_unres = _draft_for("annual leave", [("full-time employee", "annual_leave")], recs)
    ca_unres.status = "UNRESOLVED"
    ca_unres.unresolved_findings = [
        Finding(
            check="NLI",
            finding_type="NLI_BORDERLINE",
            severity="WARNING",
            message="Sentence nuance borderline.",
            source="nli",
        )
    ]
    ans_partial = resolve(ca_unres, db_session=session)
    assert ans_partial.overall_status == "PARTIAL"
    assert len(ans_partial.final_claims) == 1
    assert len(ans_partial.critic_unresolved_findings) == 1

    # 3. Exact determinism across repeated runs
    ca_meal = _draft_for("daily meal allowance", [("domestic travel", "daily_meal_allowance")], recs)
    r1 = resolve(ca_meal, db_session=session)
    r2 = resolve(ca_meal, db_session=session)
    d1 = r1.model_dump(mode="json", exclude={"created_at", "run_id", "timings"})
    d2 = r2.model_dump(mode="json", exclude={"created_at", "run_id", "timings"})
    assert d1 == d2

    # 4. Zero mutations to core ledger tables
    after = _snapshot_ledger_state(session)
    assert after == before


def test_api_resolve_ask_and_resolver_runs(resolver_db, monkeypatch: pytest.MonkeyPatch) -> None:
    session, recs = resolver_db
    before = _snapshot_ledger_state(session)
    cl20, d20 = recs["leave_20"]

    def _override_db():
        yield session

    monkeypatch.setenv("CRITIC_LLM_MODE", "off")
    app.dependency_overrides[get_db] = _override_db
    app.dependency_overrides[get_synth_client] = _add_leave_fake_llm
    app.dependency_overrides[get_critic_client] = lambda: None

    try:
        client = TestClient(app)

        # POST /resolve 422 when empty
        assert client.post("/resolve", json={}).status_code == 422

        # POST /resolve 200 with DraftAnswer
        ca = _draft_for("annual leave", [("full-time employee", "annual_leave")], recs)
        r_res = client.post("/resolve", json={"checked_answer": ca.model_dump(mode="json")})
        assert r_res.status_code == 200
        res_body = r_res.json()
        assert res_body["overall_status"] == "RESOLVED"
        assert res_body["final_claims"][0]["value"] == "24"
        assert res_body["run_id"] is not None

        # POST /ask returns additive resolution field and persists ResolverRun
        r_ask = client.post("/ask", json={"question": "annual leave days", "as_of": "2026-12-08"})
        assert r_ask.status_code == 200
        ask_body = r_ask.json()
        assert ask_body["resolution"] is not None
        assert ask_body["resolution"]["overall_status"] == "RESOLVED"
        vals = {fc["value"] for fc in ask_body["resolution"]["final_claims"]}
        assert "24" in vals

        # GET /resolver/runs lists stored runs
        r_runs = client.get("/resolver/runs?limit=5")
        assert r_runs.status_code == 200
        runs = r_runs.json()
        assert len(runs) >= 2

        # Unexpected resolver exception inside /ask emits warning instead of 500
        def _boom_resolve(*args: Any, **kwargs: Any) -> ResolvedAnswer:
            raise RuntimeError("simulated resolver failure")

        monkeypatch.setattr("truthguard.api.main.resolve", _boom_resolve)
        r_warn = client.post("/ask", json={"question": "annual leave days", "as_of": "2026-12-08"})
        assert r_warn.status_code == 200
        warn_body = r_warn.json()
        assert warn_body["resolution"] is None
        assert "simulated resolver failure" in (warn_body["resolver_warning"] or "")

        # Verify ledger tables untouched even across /ask & /resolve
        after = _snapshot_ledger_state(session)
        assert after == before
        # Confirm ResolverRun rows exist
        assert session.execute(select(func.count(ResolverRun.id))).scalar_one() >= 2
    finally:
        app.dependency_overrides.pop(get_db, None)
        app.dependency_overrides.pop(get_synth_client, None)
        app.dependency_overrides.pop(get_critic_client, None)
