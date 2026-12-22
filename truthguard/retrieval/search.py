"""Hybrid keyword + vector search with SQL metadata filters and Reciprocal Rank Fusion."""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass, field
from datetime import date
from typing import Optional
from uuid import UUID

from sqlalchemy import case, func, or_, select
from sqlalchemy.orm import Session

from truthguard.ingestion.proposer import _load_env
from truthguard.ledger.embeddings import embed
from truthguard.ledger.models import Claim, Document, DocumentChunk
from truthguard.retrieval.query_analysis import (
    cadence_overlap_score,
    extract_content_tokens,
    is_structural_meta_predicate,
    query_asks_meta_relation,
)

logger = logging.getLogger(__name__)

RRF_K = 60
DEFAULT_VECTOR_MIN_SIMILARITY = 0.725


def get_vector_min_similarity() -> float:
    """Return calibrated VECTOR_MIN_SIMILARITY floor from environment."""
    _load_env()
    raw = os.getenv("VECTOR_MIN_SIMILARITY")
    if raw is None or not raw.strip():
        return DEFAULT_VECTOR_MIN_SIMILARITY
    try:
        return float(raw.strip())
    except ValueError:
        logger.warning(
            "Invalid VECTOR_MIN_SIMILARITY=%r; using default %.3f",
            raw,
            DEFAULT_VECTOR_MIN_SIMILARITY,
        )
        return DEFAULT_VECTOR_MIN_SIMILARITY


@dataclass
class RankedClaimHit:
    """A claim returned from hybrid search with its fused RRF score and match sources."""

    claim: Claim
    doc_title: str
    doc_issue_date: Optional[date]
    fused_score: float
    matched_by: list[str] = field(default_factory=list)
    vector_similarity: Optional[float] = None


@dataclass
class RankedChunkHit:
    """A chunk returned from hybrid search with its fused RRF score."""

    chunk: DocumentChunk
    doc_title: str
    fused_score: float
    vector_similarity: Optional[float] = None


@dataclass
class HybridSearchOutput:
    """Combined hybrid search results and per-list rank debug metadata."""

    claims: list[RankedClaimHit]
    chunks: list[RankedChunkHit]
    claim_keyword_ranks: dict[str, int]
    claim_vector_ranks: dict[str, int]
    chunk_keyword_ranks: dict[str, int]
    chunk_vector_ranks: dict[str, int]


def _apply_claim_filters(
    stmt,
    as_of: date,
    asker_scope: Optional[str],
    include_inactive: bool,
):
    """Apply status, effective date window, and scope filters in SQL."""
    if not include_inactive:
        stmt = stmt.where(Claim.status == "approved")
        stmt = stmt.where(
            or_(Claim.effective_from.is_(None), Claim.effective_from <= as_of)
        )
        stmt = stmt.where(
            or_(Claim.effective_to.is_(None), Claim.effective_to >= as_of)
        )

    if asker_scope:
        norm_scope = asker_scope.strip().lower()
        scope_token = (
            norm_scope[:-1] if len(norm_scope) > 3 and norm_scope.endswith("s") else norm_scope
        )
        if len(scope_token) <= 3:
            stmt = stmt.where(
                or_(Claim.scope.is_(None), func.lower(Claim.scope) == scope_token)
            )
        else:
            stmt = stmt.where(
                or_(Claim.scope.is_(None), Claim.scope.ilike(f"%{scope_token}%"))
            )
    return stmt


def _extract_keyword_tokens(text: str) -> list[str]:
    """Return non-stopword tokens for Postgres full-text search."""
    return extract_content_tokens(text)


def _keyword_query_string(text: str) -> Optional[str]:
    """Build an OR query from non-stopword terms, or None if no meaningful terms remain."""
    tokens = _extract_keyword_tokens(text)
    if not tokens:
        return None
    return " OR ".join(tokens)


def hybrid_search(
    session: Session,
    query: str,
    as_of: date,
    asker_scope: Optional[str] = None,
    top_k: int = 10,
    include_inactive: bool = False,
    candidate_limit: int = 30,
    min_vector_similarity: Optional[float] = None,
) -> HybridSearchOutput:
    """Run 4-list hybrid keyword + vector search with similarity floor and RRF (k=60)."""
    q_vec = embed([query])[0]
    min_vec_sim = (
        min_vector_similarity
        if min_vector_similarity is not None
        else get_vector_min_similarity()
    )
    max_cosine_dist = max(0.0, 1.0 - min_vec_sim) + 1e-6

    kw_tokens = _extract_keyword_tokens(query)
    fts_query_str = " OR ".join(kw_tokens) if kw_tokens else None
    fetch_limit = max(candidate_limit, top_k * 5, 50)

    # 1. Claim keyword search & 3. Chunk keyword search (skipped if only stopwords)
    claim_kw_rows = []
    chunk_kw_rows = []
    if fts_query_str:
        ts_query = func.websearch_to_tsquery("english", fts_query_str)
        ck_stmt = (
            select(
                Claim,
                Document.title,
                Document.issue_date,
                func.ts_rank_cd(Claim.tsv, ts_query).label("rank_score"),
            )
            .join(Document, Claim.doc_id == Document.doc_id)
            .where(Claim.tsv.op("@@")(ts_query))
        )
        ck_stmt = _apply_claim_filters(ck_stmt, as_of, asker_scope, include_inactive)

        chk_stmt = (
            select(
                DocumentChunk,
                Document.title,
                func.ts_rank_cd(DocumentChunk.tsv, ts_query).label("rank_score"),
            )
            .join(Document, DocumentChunk.doc_id == Document.doc_id)
            .where(DocumentChunk.tsv.op("@@")(ts_query))
        )

        # When the question has multiple non-stopword terms, require at least 2 matching terms
        # so single broad terms (e.g. "leave" in "parental leave for fathers") do not match.
        if len(kw_tokens) >= 2:
            claim_term_hits = sum(
                case(
                    (Claim.tsv.op("@@")(func.plainto_tsquery("english", tok)), 1),
                    else_=0,
                )
                for tok in kw_tokens
            )
            ck_stmt = ck_stmt.where(claim_term_hits >= 2)

            chunk_term_hits = sum(
                case(
                    (DocumentChunk.tsv.op("@@")(func.plainto_tsquery("english", tok)), 1),
                    else_=0,
                )
                for tok in kw_tokens
            )
            chk_stmt = chk_stmt.where(chunk_term_hits >= 2)

        ck_stmt = ck_stmt.order_by(func.ts_rank_cd(Claim.tsv, ts_query).desc()).limit(
            fetch_limit
        )
        claim_kw_rows = session.execute(ck_stmt).all()

        chk_stmt = chk_stmt.order_by(
            func.ts_rank_cd(DocumentChunk.tsv, ts_query).desc()
        ).limit(fetch_limit)
        chunk_kw_rows = session.execute(chk_stmt).all()

    # 2. Claim vector search (drop claims below VECTOR_MIN_SIMILARITY)
    cv_dist = Claim.embedding.cosine_distance(q_vec)
    cv_stmt = (
        select(Claim, Document.title, Document.issue_date, cv_dist.label("dist"))
        .join(Document, Claim.doc_id == Document.doc_id)
        .where(Claim.embedding.is_not(None))
        .where(cv_dist <= max_cosine_dist)
    )
    cv_stmt = _apply_claim_filters(cv_stmt, as_of, asker_scope, include_inactive)
    cv_stmt = cv_stmt.order_by(cv_dist.asc()).limit(fetch_limit)
    claim_vec_rows = [
        (cl, d_title, d_issue, dist)
        for cl, d_title, d_issue, dist in session.execute(cv_stmt).all()
        if dist is not None and (1.0 - float(dist)) >= min_vec_sim
    ]

    # 4. Chunk vector search (drop chunks below VECTOR_MIN_SIMILARITY)
    chv_dist = DocumentChunk.embedding.cosine_distance(q_vec)
    chv_stmt = (
        select(DocumentChunk, Document.title, chv_dist.label("dist"))
        .join(Document, DocumentChunk.doc_id == Document.doc_id)
        .where(DocumentChunk.embedding.is_not(None))
        .where(chv_dist <= max_cosine_dist)
        .order_by(chv_dist.asc())
        .limit(fetch_limit)
    )
    chunk_vec_rows = [
        (ch, doc_title, dist)
        for ch, doc_title, dist in session.execute(chv_stmt).all()
        if dist is not None and (1.0 - float(dist)) >= min_vec_sim
    ]

    # RRF over chunks (chunk_keyword + chunk_vector)
    chunk_scores: dict[UUID, float] = {}
    chunk_objs: dict[UUID, tuple[DocumentChunk, str]] = {}
    chunk_vec_sims: dict[UUID, float] = {}
    chunk_kw_ranks: dict[str, int] = {}
    chunk_vec_ranks: dict[str, int] = {}

    for rank, (ch, doc_title, _) in enumerate(chunk_kw_rows, start=1):
        chunk_kw_ranks[str(ch.chunk_id)] = rank
        chunk_scores[ch.chunk_id] = chunk_scores.get(ch.chunk_id, 0.0) + 1.0 / (RRF_K + rank)
        chunk_objs[ch.chunk_id] = (ch, doc_title)

    for rank, (ch, doc_title, dist) in enumerate(chunk_vec_rows, start=1):
        chunk_vec_ranks[str(ch.chunk_id)] = rank
        chunk_scores[ch.chunk_id] = chunk_scores.get(ch.chunk_id, 0.0) + 1.0 / (RRF_K + rank)
        chunk_objs[ch.chunk_id] = (ch, doc_title)
        if dist is not None:
            chunk_vec_sims[ch.chunk_id] = round(1.0 - float(dist), 4)

    ranked_chunks = [
        RankedChunkHit(
            chunk=chunk_objs[cid][0],
            doc_title=chunk_objs[cid][1],
            fused_score=round(score, 6),
            vector_similarity=chunk_vec_sims.get(cid),
        )
        for cid, score in sorted(
            chunk_scores.items(), key=lambda kv: (-kv[1], str(kv[0]))
        )[:top_k]
    ]

    # RRF over claims across all 4 lists (claim_kw, claim_vec, + chunk_kw/chunk_vec boosts)
    claim_scores: dict[UUID, float] = {}
    claim_objs: dict[UUID, tuple[Claim, str, Optional[date]]] = {}
    claim_sources: dict[UUID, set[str]] = {}
    claim_vec_sims: dict[UUID, float] = {}
    claim_kw_ranks: dict[str, int] = {}
    claim_vec_ranks: dict[str, int] = {}

    for rank, (cl, d_title, d_issue, _) in enumerate(claim_kw_rows, start=1):
        claim_kw_ranks[str(cl.claim_id)] = rank
        claim_scores[cl.claim_id] = claim_scores.get(cl.claim_id, 0.0) + 1.0 / (
            RRF_K + rank
        )
        claim_objs[cl.claim_id] = (cl, d_title, d_issue)
        claim_sources.setdefault(cl.claim_id, set()).add("keyword")

    for rank, (cl, d_title, d_issue, dist) in enumerate(claim_vec_rows, start=1):
        claim_vec_ranks[str(cl.claim_id)] = rank
        claim_scores[cl.claim_id] = claim_scores.get(cl.claim_id, 0.0) + 1.0 / (
            RRF_K + rank
        )
        claim_objs[cl.claim_id] = (cl, d_title, d_issue)
        claim_sources.setdefault(cl.claim_id, set()).add("vector")
        if dist is not None:
            claim_vec_sims[cl.claim_id] = round(1.0 - float(dist), 4)

    # Inherit RRF signal from chunk_keyword and chunk_vector for active claims inside those chunks
    if chunk_objs:
        chunk_claim_stmt = select(Claim, Document.title, Document.issue_date).join(
            Document, Claim.doc_id == Document.doc_id
        ).where(Claim.chunk_id.in_(list(chunk_objs.keys())))
        chunk_claim_stmt = _apply_claim_filters(
            chunk_claim_stmt, as_of, asker_scope, include_inactive
        )
        for cl, d_title, d_issue in session.execute(chunk_claim_stmt).all():
            cid_str = str(cl.chunk_id)
            if cid_str in chunk_kw_ranks:
                claim_scores[cl.claim_id] = claim_scores.get(cl.claim_id, 0.0) + 0.5 / (
                    RRF_K + chunk_kw_ranks[cid_str]
                )
                claim_sources.setdefault(cl.claim_id, set()).add("keyword")
            if cid_str in chunk_vec_ranks:
                claim_scores[cl.claim_id] = claim_scores.get(cl.claim_id, 0.0) + 0.5 / (
                    RRF_K + chunk_vec_ranks[cid_str]
                )
                claim_sources.setdefault(cl.claim_id, set()).add("vector")
            claim_objs.setdefault(cl.claim_id, (cl, d_title, d_issue))

    # Demote structural meta-pointer predicates below substantive claims unless explicitly asked,
    # and apply a bounded boost when normalized temporal recurrence (e.g. 'per year' <-> 'per calendar year') aligns.
    asks_meta = query_asks_meta_relation(query)
    for cid in list(claim_scores.keys()):
        cl = claim_objs[cid][0]
        if not asks_meta and is_structural_meta_predicate(cl.predicate):
            claim_scores[cid] *= 0.25
        else:
            cad_hits = cadence_overlap_score(
                query, f"{cl.claim_text} {cl.predicate.replace('_', ' ')} {cl.unit or ''}"
            )
            if cad_hits > 0:
                claim_scores[cid] += 0.004 * cad_hits

    ranked_claims = [
        RankedClaimHit(
            claim=claim_objs[cid][0],
            doc_title=claim_objs[cid][1],
            doc_issue_date=claim_objs[cid][2],
            fused_score=round(score, 6),
            matched_by=sorted(claim_sources.get(cid, set())),
            vector_similarity=claim_vec_sims.get(cid),
        )
        for cid, score in sorted(
            claim_scores.items(), key=lambda kv: (-kv[1], str(kv[0]))
        )[:top_k]
    ]

    return HybridSearchOutput(
        claims=ranked_claims,
        chunks=ranked_chunks,
        claim_keyword_ranks=claim_kw_ranks,
        claim_vector_ranks=claim_vec_ranks,
        chunk_keyword_ranks=chunk_kw_ranks,
        chunk_vector_ranks=chunk_vec_ranks,
    )
