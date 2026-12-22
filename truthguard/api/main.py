"""FastAPI application exposing TruthGuard ingestion and Truth Ledger endpoints."""

from __future__ import annotations

import logging
import os
import shutil
import tempfile
from contextlib import asynccontextmanager
from datetime import date
from pathlib import Path
from typing import Any, Optional
from uuid import UUID

from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator, model_validator
from sqlalchemy import func, or_, select, text
from sqlalchemy.orm import Session, aliased

from truthguard.critic.critic import critique
from truthguard.critic.loop import run_checked_answer
from truthguard.critic.schemas import CheckedAnswer, CriticReport
from truthguard.ingestion.ingest import IngestReport, ingest_file
from truthguard.ledger.db import get_db
from truthguard.ledger.models import (
    Claim,
    CriticRun,
    Document,
    DocumentChunk,
    ResolverRun,
    SupersessionLink,
)
from truthguard.llm_provider import (
    ProviderUnavailable,
    USER_FRIENDLY_BUSY_MESSAGE,
    get_llm_settings,
    get_llm_status,
    verify_all_models_on_startup,
)
from truthguard.resolver.resolver import resolve
from truthguard.resolver.schemas import ResolvedAnswer
from truthguard.retrieval.retriever import RetrievalResult, retrieve
from truthguard.synthesis.schemas import CriticFinding, DraftAnswer
from truthguard.synthesis.synthesizer import RevisionLimitReached, synthesize

logger = logging.getLogger(__name__)


def _startup_verify_models() -> None:
    """Safely verify configured Gemini & OpenRouter model catalogs on server startup."""
    if os.getenv("PYTEST_CURRENT_TEST") or os.getenv("TRUTHGUARD_SKIP_STARTUP_CATALOG_CHECK") == "1":
        return
    try:
        cfg = get_llm_settings()
        res = verify_all_models_on_startup(cfg)
        or_res = res.get("openrouter") or {}
        if or_res.get("suggested_replacements"):
            logger.warning(
                "OpenRouter text replacement candidate(s) available: %s",
                or_res["suggested_replacements"],
            )
    except Exception as exc:
        logger.warning("Startup model verification skipped due to non-fatal error: %s", exc)


@asynccontextmanager
async def _lifespan(_: FastAPI):
    _startup_verify_models()
    yield


app = FastAPI(
    title="TruthGuard API",
    description="Conflict-aware document QA Truth Ledger API",
    version="0.1.0",
    lifespan=_lifespan,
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


class RetrieveRequest(BaseModel):
    """Request body for hybrid TruthGuard retrieval."""

    question: str
    as_of: Optional[date] = None
    asker_scope: Optional[str] = None
    top_k: int = Field(default=10, ge=1, le=50)

    @field_validator("question")
    @classmethod
    def _non_empty_question(cls, val: str) -> str:
        cleaned = val.strip()
        if not cleaned:
            raise ValueError("question must not be empty")
        return cleaned

    @field_validator("as_of", mode="before")
    @classmethod
    def _empty_date_to_none(cls, val: Any) -> Any:
        if val == "":
            return None
        return val


class SynthesizeRequest(RetrieveRequest):
    """Request body for grounded DraftAnswer synthesis."""

    previous_draft: Optional[DraftAnswer] = None
    critic_findings: Optional[list[CriticFinding]] = None


class CritiqueRequest(BaseModel):
    """Request body for standalone Critic evaluation of a DraftAnswer."""

    draft: DraftAnswer
    as_of: Optional[date] = None
    asker_scope: Optional[str] = None
    top_k: int = Field(default=10, ge=1, le=50)

    @field_validator("as_of", mode="before")
    @classmethod
    def _empty_date_to_none(cls, val: Any) -> Any:
        if val == "":
            return None
        return val


class ResolveRequest(BaseModel):
    """Request body for standalone deterministic Authority Calculus resolution."""

    checked_answer: Optional[CheckedAnswer] = None
    draft: Optional[DraftAnswer] = None
    as_of: Optional[date] = None
    asker_scope: Optional[str] = None

    @field_validator("as_of", mode="before")
    @classmethod
    def _empty_date_to_none(cls, val: Any) -> Any:
        if val == "":
            return None
        return val

    @model_validator(mode="after")
    def _require_checked_or_draft(self) -> "ResolveRequest":
        if self.checked_answer is None and self.draft is None:
            raise ValueError("Either checked_answer or draft must be provided")
        return self


class AskResponse(CheckedAnswer):
    """Additive /ask response extending CheckedAnswer with Step 5 Authority Calculus resolution."""

    resolution: Optional[ResolvedAnswer] = None
    resolver_warning: Optional[str] = None


def get_synth_client() -> Any | None:
    """Dependency hook for injecting a fake Synthesizer LLM client during tests."""
    return None


def get_critic_client() -> Any | None:
    """Dependency hook for injecting a fake Critic LLM client during tests."""
    return None


def _is_rate_limit_error(exc: Exception) -> bool:
    """Detect HTTP 429 / quota / rate limit errors across LLM provider SDKs."""
    status_code = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    if status_code == 429:
        return True
    name = type(exc).__name__.lower()
    msg = str(exc).lower()
    return (
        "ratelimit" in name
        or "resource_exhausted" in msg
        or "429" in msg
        or "rate limit" in msg
        or "quota" in msg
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
    except ProviderUnavailable:
        raise HTTPException(
            status_code=503,
            detail=USER_FRIENDLY_BUSY_MESSAGE,
        )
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
    """List all ingested documents with claim and chunk counts ordered by creation time descending."""
    claim_counts_sq = (
        select(Claim.doc_id, func.count(Claim.claim_id).label("claim_count"))
        .group_by(Claim.doc_id)
        .subquery()
    )
    chunk_counts_sq = (
        select(
            DocumentChunk.doc_id,
            func.count(DocumentChunk.chunk_id).label("chunk_count"),
        )
        .group_by(DocumentChunk.doc_id)
        .subquery()
    )
    stmt = (
        select(
            Document,
            func.coalesce(claim_counts_sq.c.claim_count, 0).label("claim_count"),
            func.coalesce(chunk_counts_sq.c.chunk_count, 0).label("chunk_count"),
        )
        .outerjoin(claim_counts_sq, claim_counts_sq.c.doc_id == Document.doc_id)
        .outerjoin(chunk_counts_sq, chunk_counts_sq.c.doc_id == Document.doc_id)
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
            "chunk_count": int(chunk_count),
        }
        for d, claim_count, chunk_count in rows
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
            "chunk_id": str(c.chunk_id) if c.chunk_id else None,
            "document_title": document_title,
            "claim_text": c.claim_text,
            "subject": c.subject,
            "predicate": c.predicate,
            "attribute": c.predicate,
            "raw_attribute": c.raw_attribute,
            "value": c.value,
            "unit": c.unit,
            "scope": c.scope,
            "effective_from": c.effective_from.isoformat() if c.effective_from else None,
            "effective_to": c.effective_to.isoformat() if c.effective_to else None,
            "authority_tier": c.authority_tier,
            "status": c.status,
            "review_state": c.review_state,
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


@app.post("/retrieve", response_model=RetrievalResult)
def retrieve_endpoint(
    payload: RetrieveRequest,
    db: Session = Depends(get_db),
) -> RetrievalResult:
    """Run hybrid keyword + vector + ledger-key retrieval against the Truth Ledger."""
    return retrieve(
        question=payload.question,
        as_of=payload.as_of,
        asker_scope=payload.asker_scope,
        top_k=payload.top_k,
        session=db,
    )


@app.post("/synthesize", response_model=DraftAnswer)
def synthesize_endpoint(
    payload: SynthesizeRequest,
    db: Session = Depends(get_db),
    llm_client: Any | None = Depends(get_synth_client),
) -> DraftAnswer:
    """Retrieve evidence and draft a grounded atomic DraftAnswer (no DB writes)."""
    retrieval_result = retrieve(
        question=payload.question,
        as_of=payload.as_of,
        asker_scope=payload.asker_scope,
        top_k=payload.top_k,
        session=db,
    )
    try:
        return synthesize(
            retrieval_result=retrieval_result,
            previous_draft=payload.previous_draft,
            critic_findings=payload.critic_findings,
            client=llm_client,
            use_cache=(llm_client is None),
        )
    except ProviderUnavailable:
        raise HTTPException(
            status_code=503,
            detail=USER_FRIENDLY_BUSY_MESSAGE,
        )
    except RevisionLimitReached as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Synthesis failed")
        if _is_rate_limit_error(exc):
            raise HTTPException(
                status_code=429,
                detail=f"LLM provider rate-limited the request: {exc}",
            ) from exc
        raise HTTPException(
            status_code=502,
            detail=f"LLM synthesis failed: {exc}",
        ) from exc


@app.post("/ask", response_model=AskResponse)
def ask_endpoint(
    payload: RetrieveRequest,
    db: Session = Depends(get_db),
    synth_client: Any | None = Depends(get_synth_client),
    critic_client: Any | None = Depends(get_critic_client),
) -> AskResponse:
    """Run retrieve -> synthesize -> Red-Team Critic loop -> Step 5 Resolver and persist logs."""
    try:
        checked = run_checked_answer(
            question=payload.question,
            as_of=payload.as_of,
            asker_scope=payload.asker_scope,
            top_k=payload.top_k,
            synthesizer_client=synth_client,
            critic_client=critic_client,
            session=db,
            persist_run=True,
        )
    except ProviderUnavailable:
        raise HTTPException(
            status_code=503,
            detail=USER_FRIENDLY_BUSY_MESSAGE,
        )
    except RevisionLimitReached as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("/ask pipeline failed")
        if _is_rate_limit_error(exc):
            raise HTTPException(
                status_code=429,
                detail=f"LLM provider rate-limited the request: {exc}",
            ) from exc
        raise HTTPException(
            status_code=502,
            detail=f"TruthGuard /ask failed during synthesis: {exc}",
        ) from exc

    resolution: Optional[ResolvedAnswer] = None
    resolver_warning: Optional[str] = None
    try:
        resolution = resolve(
            checked_answer=checked,
            db_session=db,
            as_of=payload.as_of,
            asker_scope=payload.asker_scope,
            persist_run=True,
        )
    except Exception as exc:
        logger.exception("Step 5 Resolver failed unexpectedly during /ask")
        db.rollback()
        resolver_warning = f"Resolver could not complete resolution: {exc}"

    return AskResponse(
        **checked.model_dump(),
        resolution=resolution,
        resolver_warning=resolver_warning,
    )


@app.post("/resolve", response_model=ResolvedAnswer)
def resolve_endpoint(
    payload: ResolveRequest,
    db: Session = Depends(get_db),
) -> ResolvedAnswer:
    """Run deterministic Authority Calculus resolution on a CheckedAnswer or DraftAnswer."""
    target = payload.checked_answer if payload.checked_answer is not None else payload.draft
    assert target is not None
    return resolve(
        checked_answer=target,
        db_session=db,
        as_of=payload.as_of,
        asker_scope=payload.asker_scope,
        persist_run=True,
    )


@app.get("/llm/status")
def llm_status_endpoint() -> dict[str, Any]:
    """Return configured LLM chain and per-model circuit breaker status (no secrets)."""
    return get_llm_status()


@app.post("/critique", response_model=CriticReport)
def critique_endpoint(
    payload: CritiqueRequest,
    db: Session = Depends(get_db),
    critic_client: Any | None = Depends(get_critic_client),
) -> CriticReport:
    """Run all 5 Red-Team Critic checks and rules on a supplied DraftAnswer."""
    eff_as_of = payload.as_of or payload.draft.as_of
    eff_scope = (
        payload.asker_scope
        if payload.asker_scope is not None
        else payload.draft.asker_scope
    )
    retrieval_result = retrieve(
        question=payload.draft.question,
        as_of=eff_as_of,
        asker_scope=eff_scope,
        top_k=payload.top_k,
        session=db,
    )
    return critique(
        draft=payload.draft,
        retrieval_result=retrieval_result,
        db_session=db,
        round=payload.draft.round,
        client=critic_client,
    )


@app.get("/critic/runs")
def list_critic_runs(
    limit: int = Query(default=20, ge=1, le=200),
    db: Session = Depends(get_db),
) -> list[dict[str, Any]]:
    """Return recent /ask CriticRun audit entries ordered by creation time descending."""
    stmt = select(CriticRun).order_by(CriticRun.created_at.desc()).limit(limit)
    rows = db.execute(stmt).scalars().all()
    return [
        {
            "id": str(r.id),
            "question": r.question,
            "as_of": r.as_of.isoformat() if r.as_of else None,
            "asker_scope": r.asker_scope,
            "status": r.status,
            "rounds": r.rounds,
            "llm_calls": r.llm_calls,
            "report": r.report,
            "final_draft": r.final_draft,
            "created_at": r.created_at.isoformat() if r.created_at else None,
        }
        for r in rows
    ]


@app.get("/resolver/runs")
def list_resolver_runs(
    limit: int = Query(default=20, ge=1, le=200),
    db: Session = Depends(get_db),
) -> list[dict[str, Any]]:
    """Return recent Step 5 ResolverRun audit entries ordered by creation time descending."""
    stmt = select(ResolverRun).order_by(ResolverRun.created_at.desc()).limit(limit)
    rows = db.execute(stmt).scalars().all()
    return [
        {
            "id": str(r.id),
            "question": r.question,
            "as_of": r.as_of.isoformat() if r.as_of else None,
            "asker_scope": r.asker_scope,
            "overall_status": r.overall_status,
            "report": r.report,
            "created_at": r.created_at.isoformat() if r.created_at else None,
        }
        for r in rows
    ]


@app.get("/ledger/keys")
def list_ledger_keys(db: Session = Depends(get_db)) -> list[dict[str, Any]]:
    """Return distinct (subject, attribute) ledger keys with claim counts."""
    stmt = (
        select(
            Claim.subject,
            Claim.predicate.label("attribute"),
            func.count(Claim.claim_id).label("claim_count"),
        )
        .group_by(Claim.subject, Claim.predicate)
        .order_by(func.count(Claim.claim_id).desc(), Claim.subject.asc())
    )
    rows = db.execute(stmt).all()
    return [
        {
            "subject": subj,
            "attribute": attr,
            "claim_count": int(cnt),
        }
        for subj, attr, cnt in rows
    ]


@app.get("/ledger/scopes")
def list_ledger_scopes(db: Session = Depends(get_db)) -> list[dict[str, Any]]:
    """Return distinct non-empty scope values in the ledger with claim counts."""
    stmt = (
        select(
            Claim.scope,
            func.count(Claim.claim_id).label("claim_count"),
        )
        .where(Claim.scope.is_not(None), func.length(func.trim(Claim.scope)) > 0)
        .group_by(Claim.scope)
        .order_by(Claim.scope.asc())
    )
    rows = db.execute(stmt).all()
    return [
        {
            "scope": str(scope),
            "claim_count": int(cnt),
        }
        for scope, cnt in rows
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
