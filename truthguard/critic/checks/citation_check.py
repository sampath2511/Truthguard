"""Check 4: Deterministic Citation Check against live Postgres ledger tables."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Optional
from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from truthguard.critic.schemas import Finding
from truthguard.ledger.models import Claim, Document, DocumentChunk
from truthguard.synthesis.schemas import DraftAnswer

logger = logging.getLogger(__name__)


def _norm_ws(text: str) -> str:
    """Collapse all whitespace to single spaces and strip ends."""
    return re.sub(r"\s+", " ", text).strip()


@dataclass
class CitedSourceRecord:
    """Verified DB row tuple for one cited source_id."""

    claim: Claim
    document: Document
    chunk: Optional[DocumentChunk]


@dataclass
class CitationCheckOutput:
    """Result of Check 4 reused by downstream Critic checks."""

    findings: list[Finding] = field(default_factory=list)
    valid_sources_by_answer: dict[str, list[str]] = field(default_factory=dict)
    invalid_sources_by_answer: dict[str, set[str]] = field(default_factory=dict)
    db_records: dict[str, CitedSourceRecord] = field(default_factory=dict)


def _find_newer_hash_replacement(
    session: Session, doc: Document
) -> Optional[Document]:
    """Return a newer Document sharing the same normalized title but a different content hash."""
    candidates = list(
        session.scalars(
            select(Document).where(
                func.lower(func.trim(Document.title)) == doc.title.strip().lower(),
                Document.doc_id != doc.doc_id,
                Document.content_hash != doc.content_hash,
            )
        ).all()
    )
    for cand in candidates:
        cand_newer_created = (
            cand.created_at is not None
            and doc.created_at is not None
            and cand.created_at > doc.created_at
        )
        cand_newer_issue = (
            cand.issue_date is not None
            and doc.issue_date is not None
            and cand.issue_date > doc.issue_date
        )
        if cand_newer_created or cand_newer_issue:
            return cand
    return None


def run_citation_check(
    draft: DraftAnswer, session: Session
) -> CitationCheckOutput:
    """Verify every cited source_id exists in DB, has chunk & current doc, and valid span."""
    output = CitationCheckOutput()
    all_raw_ids = sorted(
        {sid for ac in draft.claims for sid in ac.source_ids if sid}
    )

    # Batch-load all candidate claims, documents, and chunks by UUID
    parsed_uuids: dict[str, UUID] = {}
    for sid in all_raw_ids:
        try:
            parsed_uuids[sid] = UUID(str(sid))
        except ValueError:
            continue

    rows_by_id: dict[str, tuple[Claim, Document, Optional[DocumentChunk]]] = {}
    if parsed_uuids:
        stmt = (
            select(Claim, Document, DocumentChunk)
            .join(Document, Claim.doc_id == Document.doc_id)
            .outerjoin(DocumentChunk, Claim.chunk_id == DocumentChunk.chunk_id)
            .where(Claim.claim_id.in_(list(parsed_uuids.values())))
        )
        for cl, doc, ch in session.execute(stmt).all():
            rows_by_id[str(cl.claim_id)] = (cl, doc, ch)

    newer_hash_cache: dict[UUID, Optional[Document]] = {}

    for ac in draft.claims:
        valid_ids: list[str] = []
        invalid_ids: set[str] = set()

        for sid in ac.source_ids:
            reason: Optional[str] = None
            detail: dict[str, object] = {
                "answer_claim_id": ac.answer_claim_id,
                "source_id": sid,
            }

            if sid not in draft.evidence:
                reason = f"Cited source_id {sid!r} was not in the evidence provided to the Synthesizer."
                detail["check_failure"] = "not_in_synthesizer_evidence"

            row = rows_by_id.get(sid)
            if reason is None and row is None:
                reason = f"Cited source_id {sid!r} does not exist in ledger claims."
                detail["check_failure"] = "missing_claim"

            if reason is None and row is not None:
                cl, doc, ch = row
                output.db_records[sid] = CitedSourceRecord(
                    claim=cl, document=doc, chunk=ch
                )

                if cl.chunk_id is None or ch is None:
                    reason = f"Cited claim {sid!r} has missing source chunk ({cl.chunk_id})."
                    detail["check_failure"] = "missing_chunk"
                    detail["chunk_id"] = str(cl.chunk_id) if cl.chunk_id else None

                elif cl.status != "approved":
                    reason = (
                        f"Cited claim {sid!r} has status={cl.status!r}, expected 'approved'."
                    )
                    detail["check_failure"] = "status_not_approved"
                    detail["status"] = cl.status

                else:
                    if doc.doc_id not in newer_hash_cache:
                        newer_hash_cache[doc.doc_id] = _find_newer_hash_replacement(
                            session, doc
                        )
                    newer_doc = newer_hash_cache[doc.doc_id]
                    if newer_doc is not None:
                        reason = (
                            f"Cited document {doc.title!r} (hash {doc.content_hash[:8]}) "
                            f"was replaced by newer hash {newer_doc.content_hash[:8]}."
                        )
                        detail["check_failure"] = "replaced_document_hash"
                        detail["old_hash"] = doc.content_hash
                        detail["new_doc_id"] = str(newer_doc.doc_id)
                        detail["new_hash"] = newer_doc.content_hash

                if reason is None:
                    ev = draft.evidence.get(sid)
                    check_start = cl.start_char
                    check_end = cl.end_char
                    check_quote = cl.quote

                    # Detect tampered offsets/quotes in the draft's evidence payload too.
                    if ev is not None and (
                        ev.start_char != cl.start_char
                        or ev.end_char != cl.end_char
                        or _norm_ws(ev.quote) != _norm_ws(cl.quote)
                    ):
                        reason = (
                            f"Draft evidence span/quote for {sid!r} does not match stored ledger span "
                            f"[{cl.start_char}:{cl.end_char}]."
                        )
                        detail["check_failure"] = "tampered_evidence_span"
                        detail["expected_span"] = [cl.start_char, cl.end_char]
                        detail["draft_span"] = [ev.start_char, ev.end_char]
                    elif (
                        check_start < 0
                        or check_end <= check_start
                        or check_end > len(doc.full_text)
                    ):
                        reason = (
                            f"Stored char offsets [{check_start}:{check_end}] out of bounds "
                            f"for document length {len(doc.full_text)}."
                        )
                        detail["check_failure"] = "span_out_of_bounds"
                        detail["start_char"] = check_start
                        detail["end_char"] = check_end
                        detail["doc_length"] = len(doc.full_text)
                    else:
                        span_text = _norm_ws(doc.full_text[check_start:check_end])
                        norm_quote = _norm_ws(check_quote)
                        if not norm_quote or norm_quote not in span_text:
                            reason = (
                                f"Document full_text[{check_start}:{check_end}] does not contain "
                                f"the stored verbatim quote."
                            )
                            detail["check_failure"] = "quote_span_mismatch"
                            detail["quote"] = check_quote
                            detail["span_text"] = doc.full_text[check_start:check_end]
                            detail["start_char"] = check_start
                            detail["end_char"] = check_end

            if reason is not None:
                invalid_ids.add(sid)
                output.findings.append(
                    Finding(
                        check="CITATION",
                        finding_type="CITATION_INVALID",
                        severity="ERROR",
                        source="code",
                        answer_claim_id=ac.answer_claim_id,
                        ledger_claim_id=sid,
                        message=reason,
                        detail=detail,
                    )
                )
            else:
                if sid not in valid_ids:
                    valid_ids.append(sid)

        output.valid_sources_by_answer[ac.answer_claim_id] = valid_ids
        output.invalid_sources_by_answer[ac.answer_claim_id] = invalid_ids

    return output
