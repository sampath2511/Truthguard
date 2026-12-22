"""Main TruthGuard hybrid retriever assembling claims, chunks, and supersession context."""

from __future__ import annotations

import logging
import time
from datetime import date
from typing import Any, Optional
from uuid import UUID

from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from truthguard.ledger.db import get_session
from truthguard.ledger.models import Claim
from truthguard.retrieval.ledger_pull import (
    PulledClaimRecord,
    PulledLinkRecord,
    ledger_pull,
    pull_links_for_claim_ids,
)
from truthguard.retrieval.query_analysis import (
    QueryPlan,
    build_query_plan,
    cadence_overlap_score,
    is_structural_meta_predicate,
    keys_are_canonical_siblings,
    query_asks_meta_relation,
)
from truthguard.retrieval.search import get_vector_min_similarity, hybrid_search

logger = logging.getLogger(__name__)


class RetrievedClaim(BaseModel):
    """Structured claim item returned in RetrievalResult."""

    claim_id: str
    claim_text: str
    subject: str
    attribute: str
    value: str
    unit: Optional[str] = None
    scope: Optional[str] = None
    scope_unresolved: bool = False
    effective_from: Optional[date] = None
    effective_to: Optional[date] = None
    authority_tier: Optional[int] = None
    status: str = "approved"
    review_state: str = "auto_accepted"
    is_superseded: bool = False
    quote: str
    start_char: int
    end_char: int
    page: int
    doc_id: str
    doc_title: str
    doc_issue_date: Optional[date] = None
    fused_score: float = 0.0
    matched_by: list[str] = Field(default_factory=list)


class RetrievedChunk(BaseModel):
    """Structured supporting document chunk returned in RetrievalResult."""

    chunk_id: str
    doc_id: str
    text: str
    doc_title: str
    page: int
    section_title: Optional[str] = None
    fused_score: float = 0.0


class RetrievedSupersessionLink(BaseModel):
    """Supersession or conflict link touching returned claims."""

    id: str
    new_claim_id: str
    old_claim_id: str
    new_claim_text: str
    old_claim_text: str
    new_doc_title: str
    old_doc_title: str
    link_type: str
    method: str
    confidence: float


class RetrievalDebug(BaseModel):
    """Per-list rank diagnostics and stage timings."""

    claim_keyword_ranks: dict[str, int] = Field(default_factory=dict)
    claim_vector_ranks: dict[str, int] = Field(default_factory=dict)
    chunk_keyword_ranks: dict[str, int] = Field(default_factory=dict)
    chunk_vector_ranks: dict[str, int] = Field(default_factory=dict)
    timings_ms: dict[str, float] = Field(default_factory=dict)


class RetrievalResult(BaseModel):
    """Complete deterministic output of TruthGuard's hybrid retriever."""

    query_plan: QueryPlan
    claims: list[RetrievedClaim] = Field(default_factory=list)
    chunks: list[RetrievedChunk] = Field(default_factory=list)
    same_key_claims: list[RetrievedClaim] = Field(default_factory=list)
    supersession_links: list[RetrievedSupersessionLink] = Field(default_factory=list)
    scope_hidden_count: int = 0
    scope_hidden_scopes: list[str] = Field(default_factory=list)
    mapped_key_filtered_empty: bool = False
    available_scopes_for_keys: list[str] = Field(default_factory=list)
    no_relevant_evidence: bool = False
    debug: RetrievalDebug = Field(default_factory=RetrievalDebug)


MIN_SCORE_WITH_KEY_MAPPING = 0.025
MIN_VEC_SIM_WITH_KEY_MAPPING = 0.725
MIN_VEC_SIM_VECTOR_ONLY = 0.725


def _is_active_claim(
    claim: Claim, as_of: date, asker_scope: Optional[str], include_inactive: bool
) -> bool:
    """Check whether a claim passes status, effective date, and scope filters."""
    if not include_inactive:
        if claim.status != "approved":
            return False
        if claim.effective_from is not None and claim.effective_from > as_of:
            return False
        if claim.effective_to is not None and claim.effective_to < as_of:
            return False
    if asker_scope:
        norm_scope = asker_scope.strip().lower()
        scope_token = (
            norm_scope[:-1] if len(norm_scope) > 3 and norm_scope.endswith("s") else norm_scope
        )
        if claim.scope is not None:
            claim_scope = claim.scope.strip().lower()
            if len(scope_token) <= 3:
                if claim_scope != scope_token:
                    return False
            elif scope_token not in claim_scope:
                return False
    return True


def _to_retrieved_claim(
    claim: Claim,
    doc_title: str,
    doc_issue_date: Optional[date],
    fused_score: float,
    matched_by: list[str],
    asker_scope: Optional[str],
    is_superseded: bool,
) -> RetrievedClaim:
    """Serialize an ORM Claim into a RetrievedClaim schema."""
    return RetrievedClaim(
        claim_id=str(claim.claim_id),
        claim_text=claim.claim_text,
        subject=claim.subject,
        attribute=claim.predicate,
        value=claim.value,
        unit=claim.unit,
        scope=claim.scope,
        scope_unresolved=(asker_scope is None and claim.scope is not None),
        effective_from=claim.effective_from,
        effective_to=claim.effective_to,
        authority_tier=claim.authority_tier,
        status=claim.status,
        review_state=claim.review_state,
        is_superseded=is_superseded,
        quote=claim.quote,
        start_char=claim.start_char,
        end_char=claim.end_char,
        page=claim.page,
        doc_id=str(claim.doc_id),
        doc_title=doc_title,
        doc_issue_date=doc_issue_date,
        fused_score=fused_score,
        matched_by=matched_by,
    )


def _retrieve_with_session(
    session: Session,
    question: str,
    as_of: Optional[date | str] = None,
    asker_scope: Optional[str] = None,
    top_k: int = 10,
    llm_client: Any | None = None,
    include_inactive: bool = False,
    use_llm_key_mapping: Optional[bool] = None,
) -> RetrievalResult:
    """Run query analysis, hybrid search, ledger pull, and assembly synchronously."""
    t_start = time.perf_counter()

    t0 = time.perf_counter()
    plan = build_query_plan(
        session=session,
        question=question,
        as_of=as_of,
        asker_scope=asker_scope,
        use_llm_key_mapping=use_llm_key_mapping,
        llm_client=llm_client,
    )
    qa_ms = round((time.perf_counter() - t0) * 1000, 2)

    t1 = time.perf_counter()
    search_out = hybrid_search(
        session=session,
        query=plan.normalized_question,
        as_of=plan.as_of,
        asker_scope=plan.asker_scope,
        top_k=top_k,
        include_inactive=include_inactive,
    )
    search_ms = round((time.perf_counter() - t1) * 1000, 2)

    t2 = time.perf_counter()
    key_tuples = [(k.subject, k.attribute) for k in plan.candidate_keys]
    pulled = ledger_pull(
        keys=key_tuples,
        as_of=plan.as_of,
        include_inactive=True,
        session=session,
    )
    pull_ms = round((time.perf_counter() - t2) * 1000, 2)

    # Index search-ranked claims by claim_id
    has_key_mapping = len(plan.candidate_keys) > 0
    key_tuple_set = {(k.subject.lower(), k.attribute.lower()) for k in plan.candidate_keys}
    key_score_map = {(k.subject.lower(), k.attribute.lower()): k.score for k in plan.candidate_keys}

    pulled_by_id: dict[UUID, PulledClaimRecord] = {
        rec.claim.claim_id: rec for rec in pulled.claims
    }

    # Determine whether mapped ledger keys have active claims that were all filtered out by scope
    key_active_unscoped = [
        rec
        for rec in pulled.claims
        if _is_active_claim(rec.claim, plan.as_of, asker_scope=None, include_inactive=include_inactive)
    ]
    key_active_scoped = [
        rec
        for rec in key_active_unscoped
        if _is_active_claim(rec.claim, plan.as_of, asker_scope=plan.asker_scope, include_inactive=include_inactive)
    ]
    mapped_key_filtered_empty = bool(
        plan.asker_scope
        and has_key_mapping
        and len(key_active_unscoped) > 0
        and len(key_active_scoped) == 0
    )
    available_scopes_for_keys = sorted(
        {rec.claim.scope for rec in key_active_unscoped if rec.claim.scope}
    )

    vec_min_sim = get_vector_min_similarity()

    # Compute topic claims hidden by asker_scope (from mapped keys and strong unfiltered search hits)
    scope_hidden_claims: dict[UUID, str] = {}
    if plan.asker_scope:
        for rec in key_active_unscoped:
            if not _is_active_claim(
                rec.claim, plan.as_of, asker_scope=plan.asker_scope, include_inactive=include_inactive
            ):
                if rec.claim.scope:
                    scope_hidden_claims[rec.claim.claim_id] = rec.claim.scope

        unfiltered_search = hybrid_search(
            session=session,
            query=plan.normalized_question,
            as_of=plan.as_of,
            asker_scope=None,
            top_k=top_k,
            include_inactive=include_inactive,
        )
        for hit in unfiltered_search.claims:
            if hit.claim.scope and not _is_active_claim(
                hit.claim, plan.as_of, asker_scope=plan.asker_scope, include_inactive=include_inactive
            ):
                if hit.claim.claim_id in pulled_by_id or (
                    len(hit.matched_by) >= 2
                    and hit.fused_score >= MIN_SCORE_WITH_KEY_MAPPING
                    and (hit.vector_similarity is None or hit.vector_similarity >= vec_min_sim)
                ):
                    scope_hidden_claims[hit.claim.claim_id] = hit.claim.scope

    scope_hidden_count = len(scope_hidden_claims)
    scope_hidden_scopes = sorted(set(scope_hidden_claims.values()))

    primary_map: dict[UUID, tuple[Claim, str, Optional[date], float, set[str]]] = {}
    for hit in search_out.claims:
        is_mapped_key = (
            hit.claim.claim_id in pulled_by_id
            or (hit.claim.subject.lower(), hit.claim.predicate.lower()) in key_tuple_set
        )
        if has_key_mapping and not is_mapped_key:
            # When mapped keys exist and all were filtered out by scope, do not pad with weak matches
            if mapped_key_filtered_empty:
                continue
            # Drop keyword-only loose hits when a key mapping already exists
            if len(hit.matched_by) == 1 and "keyword" in hit.matched_by and "vector" not in hit.matched_by:
                continue
            if hit.vector_similarity is not None and hit.vector_similarity < vec_min_sim:
                continue
            if hit.vector_similarity is None and "vector" not in hit.matched_by and hit.fused_score < MIN_SCORE_WITH_KEY_MAPPING:
                continue

        if (
            not has_key_mapping
            and len(hit.matched_by) == 1
            and "vector" in hit.matched_by
            and hit.vector_similarity is not None
            and hit.vector_similarity < vec_min_sim
        ):
            continue

        primary_map[hit.claim.claim_id] = (
            hit.claim,
            hit.doc_title,
            hit.doc_issue_date,
            hit.fused_score,
            set(hit.matched_by),
        )

    # Ensure active claims found via mapped keys are always included in primary claims
    asks_meta = query_asks_meta_relation(plan.normalized_question)
    for rec in pulled.claims:
        cid = rec.claim.claim_id
        cad_hits = cadence_overlap_score(
            plan.normalized_question,
            f"{rec.claim.claim_text} {rec.claim.predicate.replace('_', ' ')} {rec.claim.unit or ''}",
        )
        cad_bonus = 0.002 * cad_hits if cad_hits > 0 else 0.0
        if cid in primary_map:
            existing_score = primary_map[cid][3]
            if cad_bonus > 0 and existing_score < 0.02:
                cl_obj, d_title, d_issue, _, srcs = primary_map[cid]
                primary_map[cid] = (
                    cl_obj,
                    d_title,
                    d_issue,
                    round(existing_score + cad_bonus, 6),
                    srcs,
                )
            primary_map[cid][4].add("key")
        elif _is_active_claim(rec.claim, plan.as_of, plan.asker_scope, include_inactive):
            rec_key = (rec.claim.subject, rec.claim.predicate)
            k_score = key_score_map.get(
                (rec.claim.subject.lower(), rec.claim.predicate.lower())
            )
            if k_score is None:
                sibling_scores = [
                    k.score
                    for k in plan.candidate_keys
                    if keys_are_canonical_siblings(rec_key, (k.subject, k.attribute))
                ]
                k_score = max(sibling_scores) if sibling_scores else 0.01
            primary_map[cid] = (
                rec.claim,
                rec.doc_title,
                rec.doc_issue_date,
                round(k_score * 0.01 + cad_bonus, 6),
                {"key"},
            )

    # Collect supersession links touching ANY primary or pulled claim
    all_touched_ids = set(primary_map.keys()) | set(pulled_by_id.keys())
    extra_links, extra_linked_claims = pull_links_for_claim_ids(session, all_touched_ids)

    links_by_id: dict[UUID, PulledLinkRecord] = {
        lr.link.id: lr for lr in pulled.links + extra_links
    }

    # Drop structural meta-pointer claims (e.g. supersedes_clause) when substantive claims exist
    # and the user did not ask explicitly about supersession/amendment metadata.
    if not asks_meta:
        substantive_ids = {
            cid
            for cid, (cl, _, _, _, _) in primary_map.items()
            if not is_structural_meta_predicate(cl.predicate)
        }
        if substantive_ids:
            primary_map = {
                cid: val for cid, val in primary_map.items() if cid in substantive_ids
            }

    # Determine which claims are actively superseded as of plan.as_of
    superseded_ids: set[UUID] = set()
    for lr in links_by_id.values():
        if lr.link.link_type == "supersedes":
            if _is_active_claim(lr.new_claim, plan.as_of, plan.asker_scope, include_inactive):
                superseded_ids.add(lr.old_claim.claim_id)

    # Build primary claims list, prioritizing non-superseded active claims and RRF score
    assembled_claims = [
        _to_retrieved_claim(
            claim=cl,
            doc_title=d_title,
            doc_issue_date=d_issue,
            fused_score=f_score,
            matched_by=sorted(sources),
            asker_scope=plan.asker_scope,
            is_superseded=(cl.claim_id in superseded_ids),
        )
        for cl, d_title, d_issue, f_score, sources in primary_map.values()
    ]
    assembled_claims.sort(
        key=lambda c: (
            c.is_superseded,
            -c.fused_score,
            c.authority_tier if c.authority_tier is not None else 3,
            c.claim_id,
        )
    )

    # Build same_key_claims deduplicated against primary claims
    primary_id_set = {str(cid) for cid in primary_map.keys()}
    same_key_map: dict[UUID, PulledClaimRecord] = {}
    for rec in pulled.claims + pulled.linked_claims + extra_linked_claims:
        if str(rec.claim.claim_id) not in primary_id_set:
            same_key_map[rec.claim.claim_id] = rec

    same_key_claims = [
        _to_retrieved_claim(
            claim=rec.claim,
            doc_title=rec.doc_title,
            doc_issue_date=rec.doc_issue_date,
            fused_score=0.0,
            matched_by=["key"],
            asker_scope=plan.asker_scope,
            is_superseded=(rec.claim.claim_id in superseded_ids),
        )
        for rec in same_key_map.values()
    ]
    same_key_claims.sort(
        key=lambda c: (
            c.authority_tier if c.authority_tier is not None else 3,
            c.claim_id,
        )
    )

    retrieved_chunks = [
        RetrievedChunk(
            chunk_id=str(ch_hit.chunk.chunk_id),
            doc_id=str(ch_hit.chunk.doc_id),
            text=ch_hit.chunk.text,
            doc_title=ch_hit.doc_title,
            page=ch_hit.chunk.page,
            section_title=ch_hit.chunk.section_title,
            fused_score=ch_hit.fused_score,
        )
        for ch_hit in search_out.chunks
    ]

    supersession_links = [
        RetrievedSupersessionLink(
            id=str(lr.link.id),
            new_claim_id=str(lr.new_claim.claim_id),
            old_claim_id=str(lr.old_claim.claim_id),
            new_claim_text=lr.new_claim.claim_text,
            old_claim_text=lr.old_claim.claim_text,
            new_doc_title=lr.new_doc_title,
            old_doc_title=lr.old_doc_title,
            link_type=lr.link.link_type,
            method=lr.link.method,
            confidence=lr.link.confidence,
        )
        for lr in sorted(links_by_id.values(), key=lambda x: str(x.link.id))
    ]

    total_ms = round((time.perf_counter() - t_start) * 1000, 2)
    debug = RetrievalDebug(
        claim_keyword_ranks=search_out.claim_keyword_ranks,
        claim_vector_ranks=search_out.claim_vector_ranks,
        chunk_keyword_ranks=search_out.chunk_keyword_ranks,
        chunk_vector_ranks=search_out.chunk_vector_ranks,
        timings_ms={
            "query_analysis_ms": qa_ms,
            "search_ms": search_ms,
            "ledger_pull_ms": pull_ms,
            "total_ms": total_ms,
        },
    )

    no_relevant_evidence = bool(
        len(assembled_claims) == 0
        and not mapped_key_filtered_empty
        and scope_hidden_count == 0
    )
    if no_relevant_evidence:
        same_key_claims = []
        retrieved_chunks = []

    return RetrievalResult(
        query_plan=plan,
        claims=assembled_claims,
        chunks=retrieved_chunks,
        same_key_claims=same_key_claims,
        supersession_links=supersession_links,
        scope_hidden_count=scope_hidden_count,
        scope_hidden_scopes=scope_hidden_scopes,
        mapped_key_filtered_empty=mapped_key_filtered_empty,
        available_scopes_for_keys=available_scopes_for_keys,
        no_relevant_evidence=no_relevant_evidence,
        debug=debug,
    )


def retrieve(
    question: str,
    as_of: Optional[date | str] = None,
    asker_scope: Optional[str] = None,
    top_k: int = 10,
    session: Session | None = None,
    llm_client: Any | None = None,
    include_inactive: bool = False,
    use_llm_key_mapping: Optional[bool] = None,
) -> RetrievalResult:
    """Retrieve ranked claims, supporting chunks, same-key ledger claims, and links."""
    if session is not None:
        return _retrieve_with_session(
            session=session,
            question=question,
            as_of=as_of,
            asker_scope=asker_scope,
            top_k=top_k,
            llm_client=llm_client,
            include_inactive=include_inactive,
            use_llm_key_mapping=use_llm_key_mapping,
        )
    with get_session() as owned:
        return _retrieve_with_session(
            session=owned,
            question=question,
            as_of=as_of,
            asker_scope=asker_scope,
            top_k=top_k,
            llm_client=llm_client,
            include_inactive=include_inactive,
            use_llm_key_mapping=use_llm_key_mapping,
        )
