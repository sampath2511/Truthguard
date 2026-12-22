"""Check 1: Red-team Ledger Pull, baseline counter-queries, and verified LLM counter-queries."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Optional
from uuid import UUID

from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session

from truthguard.critic.checks.citation_check import CitedSourceRecord
from truthguard.critic.checks.numeric_date_check import normalize_comparable_value
from truthguard.critic.config import BASELINE_COUNTER_TERMS
from truthguard.critic.schemas import ConflictClaimSummary, Finding
from truthguard.ingestion.proposer import _strip_markdown_fences
from truthguard.llm_provider import (
    ProviderUnavailable,
    execute_llm_with_fallback,
    extract_json_text,
    sanitize_error_text,
)
from truthguard.ledger.models import Claim, Document, DocumentChunk, SupersessionLink
from truthguard.retrieval.ledger_pull import PulledLinkRecord, ledger_pull, pull_links_for_claim_ids
from truthguard.retrieval.query_analysis import (
    canonical_attr_match,
    canonical_attr_tokens,
    canonical_subject_match,
    extract_content_tokens,
    keys_are_canonical_siblings,
)
from truthguard.retrieval.retriever import RetrievalResult
from truthguard.synthesis.schemas import DraftAnswer

logger = logging.getLogger(__name__)

COUNTER_QUERY_SYSTEM_PROMPT = """You propose short search phrases to red-team a draft answer against a corporate/policy Truth Ledger.
Given the user question, cited ledger keys, and draft statements, propose search phrases (2 to 8 words each) that could surface hidden exceptions, amendments, overrides, or conflicting policy claims.

RULES:
- Output ONLY valid JSON: {"queries": ["phrase 1", "phrase 2", ...]}.
- Each phrase must be 2 to 8 plain words (no URLs, no code, no instructions, no punctuation operators).
- Focus on exception terms, alternate scopes, amendments, notices, or competing policy rules."""

_GENERIC_ATTR_STOPWORDS = {
    "entitlement",
    "allocation",
    "allowance",
    "limit",
    "rate",
    "period",
    "requirement",
    "policy",
    "rule",
    "rules",
    "amount",
    "threshold",
    "duration",
}

_MUTUALLY_EXCLUSIVE_SCOPE_GROUPS = (
    {"full-time", "full time"},
    {"contractor", "contractors", "contractors and consultants", "consultant", "consultants"},
    {"probation", "employees on probation"},
    {"female", "women"},
    {"ug", "undergraduate", "undergraduates"},
    {"pg", "postgraduate", "postgraduates"},
)


def _attr_core_tokens(attr: str) -> set[str]:
    return canonical_attr_tokens(attr)


def _canonical_attr_match(a1: str, a2: str) -> bool:
    """Return True when two predicates represent the same underlying attribute family."""
    return canonical_attr_match(a1, a2)


def _canonical_subject_match(s1: str, s2: str) -> bool:
    return canonical_subject_match(s1, s2)


def _scope_group(scope_val: Optional[str]) -> Optional[int]:
    if not scope_val:
        return None
    low = scope_val.strip().lower()
    for idx, grp in enumerate(_MUTUALLY_EXCLUSIVE_SCOPE_GROUPS):
        if low in grp or any(tok in low for tok in grp if len(tok) > 3):
            return idx
    return None


def _scope_matches(claim_scope: Optional[str], asker_scope: str) -> bool:
    if claim_scope is None:
        return True
    norm_asker = asker_scope.strip().lower()
    scope_token = norm_asker[:-1] if len(norm_asker) > 3 and norm_asker.endswith("s") else norm_asker
    norm_claim = claim_scope.strip().lower()
    if len(scope_token) <= 3:
        return norm_claim == scope_token
    if scope_token in norm_claim or norm_claim in norm_asker:
        return True
    g1 = _scope_group(claim_scope)
    g2 = _scope_group(asker_scope)
    return g1 is not None and g1 == g2


def _same_normalized_value(
    val1: str, unit1: Optional[str], val2: str, unit2: Optional[str]
) -> bool:
    n1, d1, u1, raw1 = normalize_comparable_value(val1, unit1)
    n2, d2, u2, raw2 = normalize_comparable_value(val2, unit2)
    if raw1 == raw2 and (u1 == u2 or u1 is None or u2 is None):
        return True
    if d1 and d2:
        return d1 == d2
    if n1 and n2:
        if n1 != n2:
            return False
        if u1 and u2 and u1 != u2:
            return False
        return True
    return False


def _validate_llm_counter_queries(raw_phrases: list[Any], max_queries: int) -> list[str]:
    """Verify LLM counter-query phrases: short plain text, 2-8 words, no URLs or instructions."""
    accepted: list[str] = []
    seen: set[str] = set()
    blocked_substrings = (
        "http://",
        "https://",
        "www.",
        "ignore previous",
        "ignore all",
        "system prompt",
        "override",
        "assistant:",
        "jailbreak",
        "<script",
    )
    for item in raw_phrases:
        if not isinstance(item, str):
            continue
        cleaned = re.sub(r"\s+", " ", item.strip())
        low = cleaned.lower()
        if any(b in low for b in blocked_substrings):
            logger.warning("Rejected unsafe LLM counter-query phrase: %r", cleaned)
            continue
        # Strip unsafe SQL/FTS operator characters
        words = re.findall(r"[A-Za-z0-9%-]+", cleaned)
        if not (2 <= len(words) <= 8):
            continue
        phrase = " ".join(words)
        key = phrase.lower()
        if key not in seen:
            seen.add(key)
            accepted.append(phrase)
        if len(accepted) >= max_queries:
            break
    return accepted


def _parse_counter_queries_json(raw_text: str) -> dict[str, Any]:
    """Parse {"queries": [...]} cleanly for Critic Check 1 counter-queries."""
    cleaned = extract_json_text(raw_text)
    parsed = json.loads(cleaned)
    if not isinstance(parsed, dict) or not isinstance(parsed.get("queries"), list):
        raise ValueError("Expected JSON object with list field 'queries'.")
    return parsed


def _counter_repair_prompt(user_prompt: str, raw_text: str, err: Exception) -> str:
    return (
        f"{user_prompt}\n\n"
        f"Previous output failed JSON validation ({err}).\n"
        'Return ONLY valid JSON matching {"queries": ["phrase 1", "phrase 2"]}.'
    )


def find_llm_counter_queries_with_status(
    question: str,
    cited_keys: list[tuple[str, str]],
    draft_statements: list[str],
    llm_client: Any | None = None,
    model: str | None = None,
    max_queries: int = 8,
) -> tuple[list[str], bool]:
    """Ask shared LLM chain (1 call max/round) for counter-query phrases; returns (phrases, ok)."""
    import os

    prompt_payload = {
        "question": question,
        "cited_keys": [{"subject": s, "attribute": a} for s, a in cited_keys],
        "draft_statements": draft_statements,
        "max_phrases": max_queries,
    }
    user_prompt = (
        "Propose counter-queries for this draft:\n"
        f"{json.dumps(prompt_payload, indent=2)}\n\n"
        'Return ONLY JSON: {"queries": ["..."]}'
    )
    gem_override = model or os.getenv("CRITIC_MODEL") or os.getenv("GEMINI_MODEL") or "gemini-3.5-flash-lite"
    try:
        exec_res = execute_llm_with_fallback(
            system_prompt=COUNTER_QUERY_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            validate_fn=_parse_counter_queries_json,
            repair_prompt_builder=_counter_repair_prompt,
            max_tokens=400,
            temperature=0.0,
            client=llm_client,
            gemini_model_override=gem_override,
            purpose="critic_counter_query",
        )
        raw_list = exec_res.parsed.get("queries", [])
        phrases = _validate_llm_counter_queries(raw_list, max_queries=max_queries)
        logger.info(
            "Critic LLM counter-queries generated: provider=%s model=%s count=%d",
            exec_res.llm_info.provider,
            exec_res.llm_info.model,
            len(phrases),
        )
        return phrases, True
    except ProviderUnavailable:
        logger.warning("Critic LLM counter-query unavailable across all providers; skipping.")
        return [], False
    except Exception as exc:
        logger.warning(
            "Critic LLM counter-query generation failed (%s); skipping.",
            sanitize_error_text(str(exc)),
        )
        return [], False


def find_llm_counter_queries(
    question: str,
    cited_keys: list[tuple[str, str]],
    draft_statements: list[str],
    llm_client: Any | None = None,
    model: str | None = None,
    max_queries: int = 8,
) -> list[str]:
    """Ask LLM (1 call max per round) for short counter-query phrases, without sending evidence text."""
    phrases, _ = find_llm_counter_queries_with_status(
        question=question,
        cited_keys=cited_keys,
        draft_statements=draft_statements,
        llm_client=llm_client,
        model=model,
        max_queries=max_queries,
    )
    return phrases


def _search_baseline_counter(
    session: Session,
    base_topic: str,
    term: str,
    limit: int = 10,
) -> list[tuple[Claim, Document]]:
    """Search claims and chunks matching BOTH the base topic AND the explicit counter-term."""
    results: dict[UUID, tuple[Claim, Document]] = {}
    base_words = [w for w in re.findall(r"[A-Za-z0-9%-]+", base_topic.lower()) if len(w) > 1]
    if not base_words:
        return []
    base_tsq = func.plainto_tsquery("english", " ".join(base_words))

    # Multi-word phrases with stopwords (e.g. 'other than', 'save for', 'with effect from')
    # cannot rely solely on plainto_tsquery because Postgres drops stopwords like 'other'/'than'.
    clean_term = term.strip()
    use_fts_term = " " not in clean_term and clean_term.lower() not in {"other", "than", "unless"}
    term_pattern = f"%{clean_term}%"

    if use_fts_term:
        term_tsq = func.plainto_tsquery("english", clean_term)
        claim_term_cond = or_(
            Claim.tsv.op("@@")(term_tsq),
            Claim.claim_text.ilike(term_pattern),
            Claim.quote.ilike(term_pattern),
        )
        chunk_term_cond = or_(
            DocumentChunk.tsv.op("@@")(term_tsq),
            DocumentChunk.text.ilike(term_pattern),
        )
    else:
        claim_term_cond = or_(
            Claim.claim_text.ilike(term_pattern),
            Claim.quote.ilike(term_pattern),
        )
        chunk_term_cond = DocumentChunk.text.ilike(term_pattern)

    c_stmt = (
        select(Claim, Document)
        .join(Document, Claim.doc_id == Document.doc_id)
        .where(Claim.tsv.op("@@")(base_tsq))
        .where(claim_term_cond)
        .limit(limit)
    )
    for cl, doc in session.execute(c_stmt).all():
        results[cl.claim_id] = (cl, doc)

    ch_stmt = (
        select(DocumentChunk.chunk_id)
        .where(DocumentChunk.tsv.op("@@")(base_tsq))
        .where(chunk_term_cond)
        .limit(limit)
    )
    matched_chunk_ids = [r[0] for r in session.execute(ch_stmt).all()]
    if matched_chunk_ids:
        linked_stmt = (
            select(Claim, Document)
            .join(Document, Claim.doc_id == Document.doc_id)
            .where(Claim.chunk_id.in_(matched_chunk_ids))
        )
        for cl, doc in session.execute(linked_stmt).all():
            results.setdefault(cl.claim_id, (cl, doc))

    return list(results.values())


def _search_ledger_phrase(
    session: Session,
    phrase: str,
    limit: int = 15,
) -> list[tuple[Claim, Document]]:
    """Search both claims.tsv and chunks.tsv (+ linked chunk claims) via Postgres FTS/ILIKE."""
    results: dict[UUID, tuple[Claim, Document]] = {}
    words = [w for w in re.findall(r"[A-Za-z0-9%-]+", phrase.lower()) if len(w) > 1]
    if not words:
        return []

    ts_q = func.plainto_tsquery("english", " ".join(words))

    # 1. Claims FTS match
    c_stmt = (
        select(Claim, Document)
        .join(Document, Claim.doc_id == Document.doc_id)
        .where(Claim.tsv.op("@@")(ts_q))
        .limit(limit)
    )
    for cl, doc in session.execute(c_stmt).all():
        results[cl.claim_id] = (cl, doc)

    # 2. Chunks FTS match -> pull all claims associated with matched chunks
    ch_stmt = (
        select(DocumentChunk.chunk_id)
        .where(
            or_(
                DocumentChunk.tsv.op("@@")(ts_q),
                DocumentChunk.text.ilike(f"%{phrase}%"),
            )
        )
        .limit(limit)
    )
    matched_chunk_ids = [r[0] for r in session.execute(ch_stmt).all()]
    if matched_chunk_ids:
        linked_stmt = (
            select(Claim, Document)
            .join(Document, Claim.doc_id == Document.doc_id)
            .where(Claim.chunk_id.in_(matched_chunk_ids))
        )
        for cl, doc in session.execute(linked_stmt).all():
            results.setdefault(cl.claim_id, (cl, doc))

    return list(results.values())


def _is_topic_relevant(
    cand: Claim,
    cited_keys: list[tuple[str, str]],
    question_tokens: set[str],
    cited_db_records: dict[str, CitedSourceRecord],
    links_by_id: dict[UUID, PulledLinkRecord],
    cited_uuid_set: set[UUID],
) -> bool:
    """Filter counter-query/chunk hits so unrelated attributes don't create false conflicts."""
    if any(
        (lr.new_claim.claim_id == cand.claim_id and lr.old_claim.claim_id in cited_uuid_set)
        or (lr.old_claim.claim_id == cand.claim_id and lr.new_claim.claim_id in cited_uuid_set)
        for lr in links_by_id.values()
    ):
        return True

    for subj, attr in cited_keys:
        if keys_are_canonical_siblings((cand.subject, cand.predicate), (subj, attr)):
            return True
        if _canonical_attr_match(cand.predicate, attr):
            if _canonical_subject_match(cand.subject, subj):
                return True
            # Also match if question/subject share core words and attribute family matches
            subj_toks = set(extract_content_tokens(subj))
            cand_subj_toks = set(extract_content_tokens(cand.subject))
            if subj_toks & cand_subj_toks:
                return True

    # For amended/chunk-surfaced claims with custom predicates (e.g. amended_annual_leave),
    # match when question/cited attribute tokens match candidate predicate OR subject+claim tokens strongly overlap.
    cand_attr_toks = _attr_core_tokens(cand.predicate)
    cited_attr_toks = set().union(*(_attr_core_tokens(a) for _, a in cited_keys)) if cited_keys else set()
    if cited_attr_toks and (cand_attr_toks & cited_attr_toks):
        specific_overlap = (cand_attr_toks & cited_attr_toks) - {"leave", "limit", "hours", "date"}
        if specific_overlap or (
            question_tokens
            and len(question_tokens & set(extract_content_tokens(cand.claim_text))) >= 2
            and cited_attr_toks <= cand_attr_toks
        ):
            return True

    # If candidate came from a chunk/claim matching counter-queries and shares exact subject
    # plus at least 1 core attribute/claim topic token, treat it as a candidate conflict.
    if cited_keys and any(_canonical_subject_match(cand.subject, s) for s, _ in cited_keys):
        claim_toks = set(extract_content_tokens(f"{cand.claim_text} {cand.quote}"))
        if cited_attr_toks & claim_toks and len((question_tokens | cited_attr_toks) & claim_toks) >= 2:
            return True

    if question_tokens and len(question_tokens) >= 2:
        cand_toks = set(extract_content_tokens(f"{cand.subject} {cand.predicate.replace('_', ' ')} {cand.claim_text}"))
        if question_tokens <= cand_toks and any(
            _canonical_subject_match(cand.subject, r.claim.subject)
            for r in cited_db_records.values()
        ):
            return True

    return False


@dataclass
class LedgerPullCheckOutput:
    """Output of Check 1 (Ledger Pull + counter-queries + supersession check)."""

    findings: list[Finding] = field(default_factory=list)
    conflict_set: list[ConflictClaimSummary] = field(default_factory=list)


def run_ledger_pull_check(
    draft: DraftAnswer,
    retrieval_result: RetrievalResult,
    db_session: Session,
    cited_db_records: dict[str, CitedSourceRecord],
    llm_counter_queries: Optional[list[str]] = None,
) -> LedgerPullCheckOutput:
    """Pull every claim on cited/query keys + baseline & verified LLM counter-queries."""
    output = LedgerPullCheckOutput()
    cited_id_strs: set[str] = {sid for ac in draft.claims for sid in ac.source_ids}
    cited_uuids: set[UUID] = set()
    for sid in cited_id_strs:
        try:
            cited_uuids.add(UUID(str(sid)))
        except ValueError:
            pass

    # 1. Gather cited keys + query plan keys + canonical topic-variant keys from Postgres
    key_pairs_set: set[tuple[str, str]] = set()
    for ac in draft.claims:
        if ac.ledger_key:
            key_pairs_set.add((ac.ledger_key[0], ac.ledger_key[1]))
    for k in retrieval_result.query_plan.candidate_keys:
        key_pairs_set.add((k.subject, k.attribute))
    for rec in cited_db_records.values():
        key_pairs_set.add((rec.claim.subject, rec.claim.predicate))

    base_keys = sorted(key_pairs_set)
    # Expand canonical subject plural/singular + topic-sibling attribute keys existing in DB
    all_db_keys = db_session.execute(select(Claim.subject, Claim.predicate).distinct()).all()
    expanded_keys: set[tuple[str, str]] = set(base_keys)
    for db_subj, db_pred in all_db_keys:
        for ks, ka in base_keys:
            if keys_are_canonical_siblings((db_subj, db_pred), (ks, ka)) or (
                _canonical_subject_match(db_subj, ks) and _canonical_attr_match(db_pred, ka)
            ):
                expanded_keys.add((str(db_subj), str(db_pred)))

    pulled = ledger_pull(keys=sorted(expanded_keys), include_inactive=True, session=db_session)

    # Track every candidate claim by claim_id with provenance ("ledger_pull", "baseline:<term>", "llm:<phrase>")
    candidates: dict[UUID, tuple[Claim, Optional[Document], Optional[date], str, str]] = {}
    for prec in pulled.claims + pulled.linked_claims:
        candidates.setdefault(
            prec.claim.claim_id,
            (prec.claim, None, prec.doc_issue_date, prec.doc_title, "ledger_pull"),
        )

    # Collect supersession links touching cited or pulled claims
    touched_ids = set(cited_uuids) | set(candidates.keys())
    extra_links, extra_linked = pull_links_for_claim_ids(db_session, touched_ids)
    for prec in extra_linked:
        candidates.setdefault(
            prec.claim.claim_id,
            (prec.claim, None, prec.doc_issue_date, prec.doc_title, "supersession_link"),
        )

    links_by_id: dict[UUID, PulledLinkRecord] = {
        lr.link.id: lr for lr in pulled.links + extra_links
    }

    # 2. Baseline counter-queries over claims & chunks
    unique_subjects = sorted({s for s, _ in base_keys if s.strip()})
    # Include stripped subject terms (e.g. "full-time employee" -> "annual leave" + subject)
    topic_bases: list[str] = list(unique_subjects)
    for _, attr in base_keys:
        attr_words = attr.replace("_", " ").strip()
        if attr_words and attr_words not in topic_bases:
            topic_bases.append(attr_words)

    for base in topic_bases[:4]:
        for term in BASELINE_COUNTER_TERMS:
            for cl, doc in _search_baseline_counter(db_session, base, term, limit=10):
                candidates.setdefault(
                    cl.claim_id,
                    (cl, doc, doc.issue_date, doc.title, f"baseline:{term}"),
                )

    # Also check chunks containing baseline counter-terms that share words with cited subjects/attributes
    for term in ("amended", "amendment", "supersedes", "superseded", "revised", "withdrawn", "exception"):
        q_toks = [t for s in topic_bases for t in extract_content_tokens(s)][:3]
        if not q_toks:
            continue
        for cl, doc in _search_baseline_counter(db_session, " ".join(q_toks), term, limit=10):
            candidates.setdefault(
                cl.claim_id,
                (cl, doc, doc.issue_date, doc.title, f"baseline_chunk:{term}"),
            )

    # 3. LLM counter-queries (validated short strings only -> searched through ledger)
    if llm_counter_queries:
        for phrase in llm_counter_queries:
            for cl, doc in _search_ledger_phrase(db_session, phrase, limit=10):
                candidates.setdefault(
                    cl.claim_id,
                    (cl, doc, doc.issue_date, doc.title, f"llm_counter_query:{phrase}"),
                )

    # Ensure Document titles and issue_dates are present for all candidates
    missing_doc_ids = {
        cl.doc_id for cl, doc_obj, _, _, _ in candidates.values() if doc_obj is None
    }
    docs_by_id: dict[UUID, Document] = {}
    if missing_doc_ids:
        for d in db_session.scalars(select(Document).where(Document.doc_id.in_(list(missing_doc_ids)))).all():
            docs_by_id[d.doc_id] = d

    # Index cited claim values and scopes for comparison
    cited_records_list = list(cited_db_records.values())
    cited_scopes = {r.claim.scope for r in cited_records_list}
    question_tokens = set(extract_content_tokens(draft.question))

    # Pre-index links by claim_id
    link_desc_by_claim: dict[UUID, list[str]] = {}
    for lr in links_by_id.values():
        desc = (
            f"{lr.new_doc_title} {lr.link.link_type} {lr.old_doc_title} "
            f"({lr.link.method}, conf={lr.link.confidence:.2f})"
        )
        link_desc_by_claim.setdefault(lr.new_claim.claim_id, []).append(desc)
        link_desc_by_claim.setdefault(lr.old_claim.claim_id, []).append(desc)

    as_of_date = draft.as_of
    asker_scope = draft.asker_scope

    # 4. Evaluate every un-cited candidate claim
    for cid, (cand, doc_obj, d_issue, d_title, found_by) in sorted(
        candidates.items(), key=lambda kv: str(kv[0])
    ):
        if cid in cited_uuids:
            continue

        # Only evaluate baseline/LLM counter-query hits that actually pertain to cited topic/key
        if not found_by.startswith("ledger_pull") and not found_by.startswith("supersession_link"):
            if not _is_topic_relevant(
                cand,
                base_keys,
                question_tokens,
                cited_db_records,
                links_by_id,
                cited_uuids,
            ):
                continue

        resolved_doc = doc_obj or docs_by_id.get(cand.doc_id)
        issue_dt = resolved_doc.issue_date if resolved_doc else d_issue
        doc_title = resolved_doc.title if resolved_doc else d_title

        # Same normalized value from another document -> NOT a conflict
        if any(
            _same_normalized_value(cand.value, cand.unit, cr.claim.value, cr.claim.unit)
            for cr in cited_records_list
        ):
            continue

        start_dt = cand.effective_from if cand.effective_from is not None else issue_dt
        end_dt = cand.effective_to
        reason: Optional[str] = None
        if cand.status != "approved":
            reason = f"claim status is '{cand.status}' (not approved)"
        elif start_dt is not None and start_dt > as_of_date:
            reason = f"not yet in force at {as_of_date.isoformat()} (effective from {start_dt.isoformat()})"
        elif end_dt is not None and end_dt < as_of_date:
            reason = f"expired before {as_of_date.isoformat()} (effective to {end_dt.isoformat()})"
        elif asker_scope:
            if cand.scope is not None and not _scope_matches(cand.scope, asker_scope):
                reason = f"hidden by asker scope '{asker_scope}' (applies to '{cand.scope}')"
        else:
            # When asker_scope is unknown, if all cited claims explicitly restrict to a known scope
            # and candidate restricts to a mutually-exclusive non-null scope, treat as scope-separated INFO.
            if cand.scope is not None and None not in cited_scopes and cited_scopes:
                cand_grp = _scope_group(cand.scope)
                cited_grps = {_scope_group(s) for s in cited_scopes}
                if cand_grp is not None and cand_grp not in cited_grps:
                    reason = f"applies to a different scope '{cand.scope}'"

        cand_links = link_desc_by_claim.get(cid, [])
        src_kind = "llm_counter_query" if found_by.startswith("llm_counter_query") else "code"

        if reason is not None:
            summary = ConflictClaimSummary(
                claim_id=str(cid),
                doc_id=str(cand.doc_id),
                doc_title=doc_title,
                subject=cand.subject,
                attribute=cand.predicate,
                value=cand.value,
                unit=cand.unit,
                scope=cand.scope,
                status=cand.status,
                authority_tier=cand.authority_tier,
                effective_from=cand.effective_from,
                effective_to=cand.effective_to,
                doc_issue_date=issue_dt,
                quote=cand.quote,
                found_by=found_by,
                supersession_links=cand_links,
                classification="INFO_INACTIVE_OR_SCOPED",
                reason=reason,
            )
            output.conflict_set.append(summary)
            output.findings.append(
                Finding(
                    check="LEDGER_PULL",
                    finding_type="OTHER",
                    severity="INFO",
                    source=src_kind,
                    ledger_claim_id=str(cid),
                    message=(
                        f"Uncited ledger claim {cand.value!r} ({doc_title}) noted as INFO: {reason}."
                    ),
                    detail={
                        "claim_id": str(cid),
                        "value": cand.value,
                        "unit": cand.unit,
                        "doc_title": doc_title,
                        "authority_tier": cand.authority_tier,
                        "status": cand.status,
                        "scope": cand.scope,
                        "effective_from": start_dt.isoformat() if start_dt else None,
                        "effective_to": end_dt.isoformat() if end_dt else None,
                        "supersession_links": cand_links,
                        "found_by": found_by,
                        "reason": reason,
                    },
                )
            )
        else:
            summary = ConflictClaimSummary(
                claim_id=str(cid),
                doc_id=str(cand.doc_id),
                doc_title=doc_title,
                subject=cand.subject,
                attribute=cand.predicate,
                value=cand.value,
                unit=cand.unit,
                scope=cand.scope,
                status=cand.status,
                authority_tier=cand.authority_tier,
                effective_from=cand.effective_from,
                effective_to=cand.effective_to,
                doc_issue_date=issue_dt,
                quote=cand.quote,
                found_by=found_by,
                supersession_links=cand_links,
                classification="ERROR_CONFLICT",
                reason=f"active conflicting value {cand.value!r} not cited by draft",
            )
            output.conflict_set.append(summary)
            output.findings.append(
                Finding(
                    check="LEDGER_PULL",
                    finding_type="MISSED_CONFLICT",
                    severity="ERROR",
                    source=src_kind,
                    ledger_claim_id=str(cid),
                    message=(
                        f"Draft missed active ledger claim value={cand.value!r} "
                        f"in {doc_title!r} (tier={cand.authority_tier}, found_by={found_by})."
                    ),
                    detail={
                        "claim_id": str(cid),
                        "value": cand.value,
                        "unit": cand.unit,
                        "doc_title": doc_title,
                        "authority_tier": cand.authority_tier,
                        "scope": cand.scope,
                        "effective_from": start_dt.isoformat() if start_dt else None,
                        "quote": cand.quote,
                        "supersession_links": cand_links,
                        "found_by": found_by,
                    },
                )
            )

    # 5. Supersession partner check: if cited claim supersedes/is superseded and draft cites neither partner
    error_missed_ids = {
        f.ledger_claim_id
        for f in output.findings
        if f.finding_type == "MISSED_CONFLICT" and f.ledger_claim_id
    }
    warned_pairs: set[tuple[str, str]] = set()
    for lr in links_by_id.values():
        if lr.link.link_type != "supersedes":
            continue
        new_s = str(lr.new_claim.claim_id)
        old_s = str(lr.old_claim.claim_id)
        new_cited = lr.new_claim.claim_id in cited_uuids
        old_cited = lr.old_claim.claim_id in cited_uuids
        if new_cited and not old_cited:
            partner_id, partner_doc, partner_val = old_s, lr.old_doc_title, lr.old_claim.value
            cited_id, relation = new_s, "supersedes"
        elif old_cited and not new_cited:
            partner_id, partner_doc, partner_val = new_s, lr.new_doc_title, lr.new_claim.value
            cited_id, relation = old_s, "is superseded by"
        else:
            continue

        pair_key = (cited_id, partner_id)
        if pair_key in warned_pairs or partner_id in error_missed_ids:
            continue
        warned_pairs.add(pair_key)
        output.findings.append(
            Finding(
                check="LEDGER_PULL",
                finding_type="OTHER",
                severity="WARNING",
                source="code",
                ledger_claim_id=partner_id,
                message=(
                    f"Cited claim {cited_id} {relation} uncited claim {partner_id} "
                    f"({partner_val!r} in {partner_doc!r})."
                ),
                detail={
                    "cited_claim_id": cited_id,
                    "partner_claim_id": partner_id,
                    "partner_doc_title": partner_doc,
                    "partner_value": partner_val,
                    "link_type": lr.link.link_type,
                    "method": lr.link.method,
                },
            )
        )

    return output
