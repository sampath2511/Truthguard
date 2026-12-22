"""Supersession and conflict detection between verified claims across documents."""

from __future__ import annotations

import json
import logging
import os
import re
from collections import defaultdict
from dataclasses import dataclass
from datetime import date
from typing import Any, Optional
from uuid import UUID

from dotenv import load_dotenv
from rapidfuzz import fuzz
from sqlalchemy import select
from sqlalchemy.orm import Session

from truthguard.ingestion.verifier import normalize_key_part
from truthguard.ledger.models import (
    Claim,
    Document,
    SupersessionLink,
    authority_tier_for_doc_type,
)

logger = logging.getLogger(__name__)

DEFAULT_LLM_MODEL_STRONG = "claude-sonnet-5-5"

EXPLICIT_SUPERSESSION_RE = re.compile(
    r"\b(?:supersedes|superseded|in\s+supersession\s+of|in\s+place\s+of|"
    r"hereby\s+cancelled|replaces|withdrawn)\b",
    re.IGNORECASE,
)
_REF_RE = re.compile(r"\bRef\s*:\s*([A-Za-z0-9/.\-_]+)", re.IGNORECASE)
_META_PREDICATES = {
    "policy_applicability",
    "supersedes_document",
    "supersedes_clause",
    "modifies_document",
}
_PREDICATE_STOPWORDS = {
    "entitlement",
    "allocation",
    "limit",
    "allowance",
    "requirement",
    "rule",
    "policy",
    "max",
    "maximum",
    "min",
    "minimum",
    "period",
    "duration",
    "rate",
}


@dataclass(frozen=True)
class LinkCandidate:
    """Proposed supersession or conflict link between two claims."""

    new_claim_id: UUID
    old_claim_id: UUID
    link_type: str  # "supersedes" | "conflict"
    confidence: float
    method: str


def _doc_date(doc: Any) -> Optional[date]:
    """Return the ordering date for a document (effective_date preferred over issue_date)."""
    return getattr(doc, "effective_date", None) or getattr(doc, "issue_date", None)


def _doc_ref_numbers(doc: Any) -> list[str]:
    """Extract reference numbers from document full_text or version."""
    refs: list[str] = []
    full_text = getattr(doc, "full_text", "") or ""
    for m in _REF_RE.finditer(full_text[:1000]):
        refs.append(m.group(1).strip())
    version = getattr(doc, "version", None)
    if version:
        refs.append(str(version).strip())
    return refs


def _resolve_target_doc(
    hint: str,
    source_doc_id: UUID,
    docs: list[Any],
    threshold: int = 75,
) -> Optional[Any]:
    """Resolve a supersession hint or quote to an existing Document by title or ref number."""
    if not hint:
        return None
    hint_clean = hint.strip()
    hint_lower = hint_clean.lower()

    best_doc = None
    best_score = 0.0

    for doc in docs:
        if doc.doc_id == source_doc_id:
            continue
        title = (getattr(doc, "title", "") or "").strip()
        if title:
            if title.lower() in hint_lower or hint_lower in title.lower():
                return doc
            score = fuzz.token_set_ratio(hint_lower, title.lower())
            if score > best_score and score >= threshold:
                best_score = score
                best_doc = doc

        for ref in _doc_ref_numbers(doc):
            if ref and ref.lower() in hint_lower:
                return doc
            if ref:
                r_score = fuzz.partial_ratio(hint_lower, ref.lower())
                if r_score > best_score and r_score >= 90:
                    best_score = r_score
                    best_doc = doc

    return best_doc


def _norm_subject(subject: str) -> str:
    """Normalize subject text including basic plural stripping."""
    s = normalize_key_part(subject)
    words = [w[:-1] if len(w) > 3 and w.endswith("s") else w for w in s.split()]
    return " ".join(words)


def _predicate_tokens(pred: str) -> set[str]:
    """Extract meaningful normalized tokens from a snake_case predicate."""
    raw_tokens = normalize_key_part(pred.replace("_", " ")).split()
    tokens = [
        t[:-1] if len(t) > 3 and t.endswith("s") else t
        for t in raw_tokens
        if t not in _PREDICATE_STOPWORDS
    ]
    return set(tokens) if tokens else set(raw_tokens)


def _keys_compatible(c1: Any, c2: Any) -> bool:
    """Return True if two claims address the same subject, attribute, and compatible scope."""
    pred1 = normalize_key_part(c1.predicate)
    pred2 = normalize_key_part(c2.predicate)
    if pred1 in _META_PREDICATES or pred2 in _META_PREDICATES:
        return False

    # Respect distinct explicit scopes (e.g. 'metro cities' vs 'other cities', 'probation' vs 'full-time')
    s1 = normalize_key_part(getattr(c1, "scope", None) or "")
    s2 = normalize_key_part(getattr(c2, "scope", None) or "")
    if s1 and s2 and s1 != s2 and s1 not in s2 and s2 not in s1:
        return False

    subj1 = _norm_subject(c1.subject)
    subj2 = _norm_subject(c2.subject)
    subj_match = subj1 == subj2 or fuzz.token_sort_ratio(subj1, subj2) >= 75
    if not subj_match:
        # Allow subject variation like 'full-time employee with >6m service' vs 'employee'
        # ONLY if neither is a distinct sub-group like 'probation' / 'contractor'
        distinct_groups = {"probation", "contractor", "consultant", "director", "female"}
        g1 = set(subj1.split()) & distinct_groups
        g2 = set(subj2.split()) & distinct_groups
        if g1 != g2:
            return False
        if fuzz.token_set_ratio(subj1, subj2) >= 85 and (
            pred1 == pred2
            or (
                ({"work", "home"} <= _predicate_tokens(pred1) or {"remote", "work"} <= _predicate_tokens(pred1))
                and ({"work", "home"} <= _predicate_tokens(pred2) or {"remote", "work"} <= _predicate_tokens(pred2))
            )
        ):
            subj_match = True
        elif pred1 != pred2:
            t1 = _predicate_tokens(pred1) | set(subj1.split())
            t2 = _predicate_tokens(pred2) | set(subj2.split())
            if len(t1 & t2) < 2:
                return False

    if pred1 == pred2:
        return True

    pt1 = _predicate_tokens(pred1)
    pt2 = _predicate_tokens(pred2)
    if pt1 == pt2:
        return True
    if pt1 and pt2:
        overlap = len(pt1 & pt2) / max(len(pt1), len(pt2))
        if overlap >= 0.6 and len(pt1 & pt2) >= 1:
            return True
    # Handle synonyms like work_from_home_limit vs remote_work_allowance
    if ({"work", "home"} <= pt1 or {"remote", "work"} <= pt1) and (
        {"work", "home"} <= pt2 or {"remote", "work"} <= pt2
    ):
        return True
    return False


def explicit_links(claims: list[Any], docs: list[Any]) -> list[LinkCandidate]:
    """Detect explicit supersession links from wording and supersedes_hint."""
    docs_by_id = {d.doc_id: d for d in docs}
    claims_by_doc: dict[UUID, list[Any]] = defaultdict(list)
    for c in claims:
        if getattr(c, "status", "approved") in {"draft", "withdrawn"}:
            continue
        claims_by_doc[c.doc_id].append(c)

    links: list[LinkCandidate] = []
    seen_pairs: set[tuple[UUID, UUID, str]] = set()

    for claim in claims:
        if getattr(claim, "status", "approved") in {"draft", "withdrawn"}:
            continue
        hint = getattr(claim, "supersedes_hint", None) or ""
        quote = getattr(claim, "quote", "") or ""
        has_wording = bool(EXPLICIT_SUPERSESSION_RE.search(quote))
        if not hint and not has_wording:
            continue

        search_text = f"{hint} {quote}".strip()
        target_doc = _resolve_target_doc(search_text, claim.doc_id, docs)
        if target_doc is None:
            continue

        new_doc = docs_by_id.get(claim.doc_id)
        if new_doc is not None:
            d_new = _doc_date(new_doc)
            d_old = _doc_date(target_doc)
            if d_new is not None and d_old is not None and d_new < d_old:
                # Guard: an older document cannot supersede a strictly newer document
                continue

        old_claims = claims_by_doc.get(target_doc.doc_id, [])
        new_doc_claims = claims_by_doc.get(claim.doc_id, [])

        # Prefer linking compatible claims between new_doc and target_doc
        matched_any = False
        for nc in new_doc_claims:
            for oc in old_claims:
                if _keys_compatible(nc, oc):
                    pair = (nc.claim_id, oc.claim_id, "supersedes")
                    if pair not in seen_pairs:
                        seen_pairs.add(pair)
                        links.append(
                            LinkCandidate(
                                new_claim_id=nc.claim_id,
                                old_claim_id=oc.claim_id,
                                link_type="supersedes",
                                confidence=0.95,
                                method="explicit",
                            )
                        )
                    matched_any = True

        # Fallback: if no topic match existed, link the supersession claim to old_claims
        if not matched_any:
            for oc in old_claims:
                pair = (claim.claim_id, oc.claim_id, "supersedes")
                if pair not in seen_pairs:
                    seen_pairs.add(pair)
                    links.append(
                        LinkCandidate(
                            new_claim_id=claim.claim_id,
                            old_claim_id=oc.claim_id,
                            link_type="supersedes",
                            confidence=0.85,
                            method="explicit",
                        )
                    )

    return links


def implicit_candidates(
    claims: list[Any],
    docs: list[Any] | None = None,
    existing_pairs: set[tuple[UUID, UUID]] | None = None,
) -> list[LinkCandidate]:
    """Find claims with the same (subject, predicate) across docs but different values.

    - If document dates clearly order them, link newer -> older (method='date_order').
    - If dates are equal or missing, emit link_type='conflict' without auto-resolving.
    """
    docs_by_id = {d.doc_id: d for d in (docs or [])}
    skip_pairs = existing_pairs or set()

    active_claims = [
        c for c in claims if getattr(c, "status", "approved") not in {"draft", "withdrawn"}
    ]

    results: list[LinkCandidate] = []
    seen: set[tuple[UUID, UUID, str]] = set()

    for i in range(len(active_claims)):
        for j in range(i + 1, len(active_claims)):
            c1, c2 = active_claims[i], active_claims[j]
            if c1.doc_id == c2.doc_id:
                continue
            if not _keys_compatible(c1, c2):
                continue
            if normalize_key_part(c1.value) == normalize_key_part(c2.value):
                continue
            if (c1.claim_id, c2.claim_id) in skip_pairs or (
                c2.claim_id,
                c1.claim_id,
            ) in skip_pairs:
                continue

            d1 = _doc_date(docs_by_id[c1.doc_id]) if c1.doc_id in docs_by_id else None
            d2 = _doc_date(docs_by_id[c2.doc_id]) if c2.doc_id in docs_by_id else None

            if d1 is not None and d2 is not None and d1 != d2:
                newer, older = (c1, c2) if d1 > d2 else (c2, c1)
                newer_doc = docs_by_id.get(newer.doc_id)
                older_doc = docs_by_id.get(older.doc_id)
                newer_tier = authority_tier_for_doc_type(
                    getattr(newer_doc, "doc_type", None)
                )
                older_tier = authority_tier_for_doc_type(
                    getattr(older_doc, "doc_type", None)
                )
                # A lower-authority source (e.g. FAQ=4, email=5) cannot silently
                # supersede a higher-authority policy/circular (tier=2); flag conflict.
                if newer_tier > older_tier:
                    pair = (newer.claim_id, older.claim_id, "conflict")
                    if pair not in seen:
                        seen.add(pair)
                        results.append(
                            LinkCandidate(
                                new_claim_id=newer.claim_id,
                                old_claim_id=older.claim_id,
                                link_type="conflict",
                                confidence=0.65,
                                method="authority_conflict",
                            )
                        )
                else:
                    pair = (newer.claim_id, older.claim_id, "supersedes")
                    if pair not in seen:
                        seen.add(pair)
                        results.append(
                            LinkCandidate(
                                new_claim_id=newer.claim_id,
                                old_claim_id=older.claim_id,
                                link_type="supersedes",
                                confidence=0.80,
                                method="date_order",
                            )
                        )
            else:
                # Equal or missing dates: surface as unresolved conflict
                first, second = (
                    (c1, c2) if str(c1.claim_id) < str(c2.claim_id) else (c2, c1)
                )
                pair = (first.claim_id, second.claim_id, "conflict")
                if pair not in seen:
                    seen.add(pair)
                    results.append(
                        LinkCandidate(
                            new_claim_id=first.claim_id,
                            old_claim_id=second.claim_id,
                            link_type="conflict",
                            confidence=0.50,
                            method="implicit_conflict",
                        )
                    )

    return results


def llm_confirm(
    new_claim: Any,
    old_claim: Any,
    new_doc: Any,
    old_doc: Any,
    client: Any | None = None,
) -> bool:
    """Optional LLM confirmation for ambiguous pairs using LLM_MODEL_STRONG.

    Enforces code-side date verification: new_doc must not be older than old_doc.
    """
    d_new = _doc_date(new_doc)
    d_old = _doc_date(old_doc)
    if d_new is None or d_old is None or d_new <= d_old:
        return False

    load_dotenv()
    model = os.getenv("LLM_MODEL_STRONG", DEFAULT_LLM_MODEL_STRONG)
    if client is None:
        import anthropic

        api_key = os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            logger.warning("ANTHROPIC_API_KEY not set; skipping llm_confirm.")
            return False
        client = anthropic.Anthropic(api_key=api_key)

    prompt = (
        f"Newer document ({getattr(new_doc, 'title', '')}, date={d_new}):\n"
        f"Claim: {new_claim.claim_text}\nQuote: {new_claim.quote}\n\n"
        f"Older document ({getattr(old_doc, 'title', '')}, date={d_old}):\n"
        f"Claim: {old_claim.claim_text}\nQuote: {old_claim.quote}\n\n"
        'Does the newer claim supersede the older claim? Reply ONLY JSON: {"supersedes": true/false}.'
    )
    response = client.messages.create(
        model=model,
        max_tokens=200,
        temperature=0,
        messages=[{"role": "user", "content": prompt}],
    )
    raw = response.content[0].text.strip()
    logger.info("llm_confirm raw output: %s", raw)
    try:
        data = json.loads(raw)
        return bool(data.get("supersedes", False))
    except Exception:
        return False


def run_supersession(
    session: Session,
    use_llm_confirm: bool = False,
    llm_client: Any | None = None,
) -> int:
    """Compute and persist new supersession and conflict links in the database."""
    docs = list(session.scalars(select(Document)).all())
    claims = list(session.scalars(select(Claim)).all())
    existing_rows = list(session.scalars(select(SupersessionLink)).all())

    existing_triples = {
        (row.new_claim_id, row.old_claim_id, row.link_type) for row in existing_rows
    }
    existing_pairs = {
        (row.new_claim_id, row.old_claim_id) for row in existing_rows
    }

    explicit = explicit_links(claims, docs)
    for link in explicit:
        existing_pairs.add((link.new_claim_id, link.old_claim_id))

    implicit = implicit_candidates(claims, docs, existing_pairs=existing_pairs)

    docs_by_id = {d.doc_id: d for d in docs}
    claims_by_id = {c.claim_id: c for c in claims}

    created = 0
    for candidate in explicit + implicit:
        triple = (candidate.new_claim_id, candidate.old_claim_id, candidate.link_type)
        if triple in existing_triples:
            continue

        method = candidate.method
        if (
            use_llm_confirm
            and candidate.link_type == "supersedes"
            and candidate.method == "date_order"
        ):
            nc = claims_by_id[candidate.new_claim_id]
            oc = claims_by_id[candidate.old_claim_id]
            confirmed = llm_confirm(
                nc, oc, docs_by_id[nc.doc_id], docs_by_id[oc.doc_id], client=llm_client
            )
            if confirmed:
                method = "date_order+llm_confirm"

        session.add(
            SupersessionLink(
                new_claim_id=candidate.new_claim_id,
                old_claim_id=candidate.old_claim_id,
                link_type=candidate.link_type,
                confidence=candidate.confidence,
                method=method,
            )
        )
        existing_triples.add(triple)
        created += 1

    return created
