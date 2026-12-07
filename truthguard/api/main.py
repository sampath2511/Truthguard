"""FastAPI application exposing TruthGuard ingestion and Truth Ledger endpoints."""

from __future__ import annotations

import logging
import shutil
import tempfile
from pathlib import Path
from typing import Any, Optional
from uuid import UUID

from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import func, or_, select, text
from sqlalchemy.orm import Session, aliased

from truthguard.ingestion.ingest import IngestReport, ingest_file
from truthguard.ledger.db import get_db
from truthguard.ledger.models import Claim, Document, SupersessionLink

logger = logging.getLogger(__name__)

app = FastAPI(
    title="TruthGuard API",
    description="Conflict-aware document QA Truth Ledger API",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health(db: Session = Depends(get_db)) -> dict[str, str]:
    """Health check verifying database connectivity."""
    try:
        db.execute(text("SELECT 1"))
        return {"status": "ok", "database": "connected"}
    except Exception as exc:
        logger.exception("Health check failed")
        raise HTTPException(status_code=503, detail=f"Database unavailable: {exc}") from exc


@app.post("/ingest", response_model=IngestReport)
async def ingest_endpoint(
    file: UploadFile = File(...),
    title: Optional[str] = Form(default=None),
    issuer: Optional[str] = Form(default=None),
    doc_type: Optional[str] = Form(default=None),
    issue_date: Optional[str] = Form(default=None),
    effective_date: Optional[str] = Form(default=None),
    version: Optional[str] = Form(default=None),
    db: Session = Depends(get_db),
) -> IngestReport:
    """Upload and ingest a PDF, DOCX, or TXT document into the Truth Ledger."""
    suffix = Path(file.filename or "upload.txt").suffix or ".txt"
    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            shutil.copyfileobj(file.file, tmp)
            tmp_path = Path(tmp.name)

        meta = {
            "title": title or Path(file.filename or "Untitled").stem,
            "issuer": issuer,
            "doc_type": doc_type,
            "issue_date": issue_date,
            "effective_date": effective_date,
            "version": version,
        }
        return ingest_file(tmp_path, meta=meta, session=db)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Ingestion failed")
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    finally:
        await file.close()
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


@app.get("/documents")
def list_documents(db: Session = Depends(get_db)) -> list[dict[str, Any]]:
    """List all ingested documents with claim counts ordered by creation time descending."""
    stmt = (
        select(Document, func.count(Claim.claim_id).label("claim_count"))
        .outerjoin(Claim, Claim.doc_id == Document.doc_id)
        .group_by(Document.doc_id)
        .order_by(Document.created_at.desc())
    )
    rows = db.execute(stmt).all()
    return [
        {
            "doc_id": str(d.doc_id),
            "title": d.title,
            "issuer": d.issuer,
            "doc_type": d.doc_type,
            "issue_date": d.issue_date.isoformat() if d.issue_date else None,
            "effective_date": d.effective_date.isoformat() if d.effective_date else None,
            "version": d.version,
            "content_hash": d.content_hash,
            "created_at": d.created_at.isoformat() if d.created_at else None,
            "claim_count": int(claim_count),
        }
        for d, claim_count in rows
    ]


@app.get("/claims")
def list_claims(
    doc_id: Optional[UUID] = Query(default=None),
    subject: Optional[str] = Query(default=None),
    db: Session = Depends(get_db),
) -> list[dict[str, Any]]:
    """Query verified claims, optionally filtered by doc_id and/or subject."""
    stmt = (
        select(Claim, Document.title.label("document_title"))
        .join(Document, Claim.doc_id == Document.doc_id)
        .order_by(Claim.created_at.desc())
    )
    if doc_id is not None:
        stmt = stmt.where(Claim.doc_id == doc_id)
    if subject:
        stmt = stmt.where(Claim.subject.ilike(f"%{subject}%"))

    rows = db.execute(stmt).all()
    return [
        {
            "claim_id": str(c.claim_id),
            "doc_id": str(c.doc_id),
            "document_title": document_title,
            "claim_text": c.claim_text,
            "subject": c.subject,
            "predicate": c.predicate,
            "value": c.value,
            "qualifiers": c.qualifiers,
            "quote": c.quote,
            "start_char": c.start_char,
            "end_char": c.end_char,
            "page": c.page,
            "section_title": c.section_title,
            "verified": c.verified,
            "needs_review": c.needs_review,
        }
        for c, document_title in rows
    ]


@app.get("/claims/{claim_id}/supersession")
def get_claim_supersession(
    claim_id: UUID, db: Session = Depends(get_db)
) -> list[dict[str, Any]]:
    """Return supersession and conflict links involving a given claim."""
    c_new = aliased(Claim)
    c_old = aliased(Claim)
    d_new = aliased(Document)
    d_old = aliased(Document)
    stmt = (
        select(SupersessionLink, c_new, c_old, d_new.title, d_old.title)
        .join(c_new, SupersessionLink.new_claim_id == c_new.claim_id)
        .join(c_old, SupersessionLink.old_claim_id == c_old.claim_id)
        .join(d_new, c_new.doc_id == d_new.doc_id)
        .join(d_old, c_old.doc_id == d_old.doc_id)
        .where(
            or_(
                SupersessionLink.new_claim_id == claim_id,
                SupersessionLink.old_claim_id == claim_id,
            )
        )
    )
    rows = db.execute(stmt).all()
    return [
        {
            "id": str(link.id),
            "new_claim_id": str(new_c.claim_id),
            "old_claim_id": str(old_c.claim_id),
            "new_claim_text": new_c.claim_text,
            "old_claim_text": old_c.claim_text,
            "new_doc_title": new_title,
            "old_doc_title": old_title,
            "link_type": link.link_type,
            "method": link.method,
            "confidence": link.confidence,
        }
        for link, new_c, old_c, new_title, old_title in rows
    ]


@app.get("/conflicts")
def list_conflicts(
    link_type: Optional[str] = Query(default=None),
    db: Session = Depends(get_db),
) -> list[dict[str, Any]]:
    """Return supersession and conflict links with both claims, document titles, dates, and quotes."""
    c_new = aliased(Claim)
    c_old = aliased(Claim)
    d_new = aliased(Document)
    d_old = aliased(Document)
    stmt = (
        select(SupersessionLink, c_new, c_old, d_new, d_old)
        .join(c_new, SupersessionLink.new_claim_id == c_new.claim_id)
        .join(c_old, SupersessionLink.old_claim_id == c_old.claim_id)
        .join(d_new, c_new.doc_id == d_new.doc_id)
        .join(d_old, c_old.doc_id == d_old.doc_id)
    )
    if link_type:
        stmt = stmt.where(SupersessionLink.link_type == link_type)
    stmt = stmt.order_by(SupersessionLink.link_type.asc())

    rows = db.execute(stmt).all()

    def _doc_date_iso(doc: Document) -> Optional[str]:
        dt = doc.effective_date or doc.issue_date
        return dt.isoformat() if dt else None

    return [
        {
            "id": str(link.id),
            "link_type": link.link_type,
            "confidence": link.confidence,
            "method": link.method,
            "claim_a": {
                "claim_id": str(claim_a.claim_id),
                "doc_id": str(claim_a.doc_id),
                "document_title": doc_a.title,
                "date": _doc_date_iso(doc_a),
                "claim_text": claim_a.claim_text,
                "subject": claim_a.subject,
                "predicate": claim_a.predicate,
                "value": claim_a.value,
                "quote": claim_a.quote,
            },
            "claim_b": {
                "claim_id": str(claim_b.claim_id),
                "doc_id": str(claim_b.doc_id),
                "document_title": doc_b.title,
                "date": _doc_date_iso(doc_b),
                "claim_text": claim_b.claim_text,
                "subject": claim_b.subject,
                "predicate": claim_b.predicate,
                "value": claim_b.value,
                "quote": claim_b.quote,
            },
        }
        for link, claim_a, claim_b, doc_a, doc_b in rows
    ]
