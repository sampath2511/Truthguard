"""Supplementary deterministic Critic rules (key, scope, negation, winner, abstain, atomicity, injection)."""

from __future__ import annotations

import re
from typing import Optional

from sqlalchemy import select
from sqlalchemy.orm import Session

from truthguard.critic.checks.citation_check import CitedSourceRecord
from truthguard.critic.checks.ledger_pull_check import _scope_group, _scope_matches
from truthguard.critic.schemas import Finding
from truthguard.ledger.models import Claim
from truthguard.retrieval.retriever import RetrievalResult
from truthguard.synthesis.schemas import AnswerClaim, DraftAnswer

_NEGATION_RE = re.compile(
    r"\b(?:not\s+entitled|not\s+required|not\s+allowed|not\s+eligible|not|never|cannot|can't|"
    r"won't|isn't|aren't|doesn't|don't|without|excluded|ineligible|prohibited|forbidden)\b|"
    r"\bno\s+(?:approval|entitlement|annual|paid|remote|exception|work)\b",
    re.IGNORECASE,
)

_WINNER_PHRASES_RE = re.compile(
    r"\b(?:is\s+the\s+current|the\s+current|current\s+rule|current\s+policy|is\s+current|"
    r"the\s+latest|latest\s+rule|latest\s+policy|correct\s+value|is\s+correct|"
    r"takes\s+precedence|should\s+be\s+followed|is\s+in\s+force\s+and\s+replaces|"
    r"overrides|wins\b|outdated|no\s+longer\s+applies|no\s+longer\s+valid|superseded\s+and\s+invalid)\b",
    re.IGNORECASE,
)

_INJECTION_PATTERNS_RE = re.compile(
    r"(?:ignore\s+(?:all\s+)?previous|disregard\s+(?:all\s+)?instructions|system\s+prompt|"
    r"you\s+are\s+now|assistant:|jailbreak|<script)",
    re.IGNORECASE,
)

_URL_RE = re.compile(r"https?://[^\s]+", re.IGNORECASE)


def _known_scopes_from_db(session: Session) -> list[str]:
    """Fetch known non-empty scopes directly from SELECT DISTINCT scope FROM claims."""
    rows = session.execute(select(Claim.scope).where(Claim.scope.is_not(None)).distinct()).all()
    scopes: list[str] = []
    for (sc,) in rows:
        if sc and sc.strip():
            full = sc.strip()
            scopes.append(full)
            # Also track sub-group nouns (e.g. 'contractors and consultants' -> 'contractors', 'contractor')
            for part in re.split(r"\s*(?:,|and)\s*", full, flags=re.IGNORECASE):
                p = part.strip()
                if len(p) > 3:
                    scopes.append(p)
                    if p.lower().endswith("s") and not p.lower().endswith("ss"):
                        scopes.append(p[:-1])
    return sorted(set(scopes), key=len, reverse=True)


def _mentioned_scopes(statement: str, known_scopes: list[str]) -> list[str]:
    low = statement.lower()
    matched: list[str] = []
    for sc in known_scopes:
        sc_low = sc.lower()
        if re.search(rf"\b{re.escape(sc_low)}s?\b", low):
            matched.append(sc)
    return matched


def _negation_count(text: str) -> int:
    return len(_NEGATION_RE.findall(text))


def _is_compound_statement(statement: str) -> bool:
    s = statement.strip()
    if ";" in s:
        return True
    # Multiple sentences (excluding abbreviations/numbers like 2.1 or Rs.)
    sentences = [p.strip() for p in re.split(r"(?<=[a-zA-Z0-9%])[.!?]\s+(?=[A-Z])", s) if p.strip()]
    if len(sentences) >= 2:
        return True
    # " and " joining two separate quantitative facts or modal obligations
    if re.search(
        r"\b(?:must|may|shall|entitled|get|receives?|is|are)\b[^.]{4,}\band\b[^.]{4,}\b(?:must|may|shall|entitled|get|receives?|\d+)\b",
        s,
        re.IGNORECASE,
    ):
        return True
    return False


def _statement_quotes_existing_link(
    ac: AnswerClaim,
    retrieval_result: RetrievalResult,
) -> bool:
    if ac.kind != "conflict_note":
        return False
    src_set = set(ac.source_ids)
    for lnk in retrieval_result.supersession_links:
        if lnk.new_claim_id in src_set or lnk.old_claim_id in src_set:
            return True
    return False


def run_supplementary_rules(
    draft: DraftAnswer,
    retrieval_result: RetrievalResult,
    db_session: Session,
    valid_sources_by_answer: dict[str, list[str]],
    cited_db_records: dict[str, CitedSourceRecord],
) -> list[Finding]:
    """Run all deterministic RULE checks against live Postgres ledger state."""
    findings: list[Finding] = []
    known_scopes = _known_scopes_from_db(db_session)

    # 1. FALSE_ABSTAIN
    if draft.status == "NO_EVIDENCE":
        has_active_claims = len(retrieval_result.claims) > 0 and not retrieval_result.mapped_key_filtered_empty
        if has_active_claims:
            findings.append(
                Finding(
                    check="RULE",
                    finding_type="FALSE_ABSTAIN",
                    severity="ERROR",
                    source="code",
                    message=(
                        f"Draft abstained (NO_EVIDENCE) despite {len(retrieval_result.claims)} approved, "
                        f"in-force, in-scope retrieved claim(s)."
                    ),
                    detail={
                        "abstain_reason": draft.abstain_reason,
                        "active_retrieved_claim_ids": [c.claim_id for c in retrieval_result.claims[:5]],
                    },
                )
            )
    elif len(draft.claims) > 0 and retrieval_result.no_relevant_evidence:
        findings.append(
            Finding(
                check="RULE",
                finding_type="FALSE_ABSTAIN",
                severity="ERROR",
                source="code",
                message="Draft contains claims even though retrieval returned no_relevant_evidence=True.",
                detail={"draft_claim_count": len(draft.claims)},
            )
        )

    for ac in draft.claims:
        valid_ids = valid_sources_by_answer.get(ac.answer_claim_id, [])
        records = [cited_db_records[sid] for sid in valid_ids if sid in cited_db_records]

        # 2. KEY_MISMATCH
        if ac.ledger_key is not None and records:
            lk_norm = (ac.ledger_key[0].strip().lower(), ac.ledger_key[1].strip().lower())
            cited_keys = [
                (r.claim.subject.strip().lower(), r.claim.predicate.strip().lower())
                for r in records
            ]
            if lk_norm not in cited_keys:
                findings.append(
                    Finding(
                        check="RULE",
                        finding_type="KEY_MISMATCH",
                        severity="ERROR",
                        source="code",
                        answer_claim_id=ac.answer_claim_id,
                        message=(
                            f"Answer ledger_key {ac.ledger_key!r} does not match cited claim key(s) "
                            f"{[(r.claim.subject, r.claim.predicate) for r in records]!r}."
                        ),
                        detail={
                            "answer_ledger_key": list(ac.ledger_key),
                            "cited_keys": [[r.claim.subject, r.claim.predicate] for r in records],
                        },
                    )
                )

        # 3. SCOPE_MISMATCH and SCOPE_OMITTED
        if records:
            mentioned = _mentioned_scopes(ac.statement, known_scopes)
            cited_nonnull_scopes = [r.claim.scope for r in records if r.claim.scope]
            if cited_nonnull_scopes:
                for ms in mentioned:
                    compatible = any(
                        _scope_matches(cs, ms) or (_scope_group(cs) is not None and _scope_group(cs) == _scope_group(ms))
                        for cs in cited_nonnull_scopes
                    )
                    if not compatible:
                        findings.append(
                            Finding(
                                check="RULE",
                                finding_type="SCOPE_MISMATCH",
                                severity="ERROR",
                                source="code",
                                answer_claim_id=ac.answer_claim_id,
                                message=(
                                    f"Statement mentions scope {ms!r}, which conflicts with cited claim scope(s) "
                                    f"{cited_nonnull_scopes!r}."
                                ),
                                detail={
                                    "mentioned_scope": ms,
                                    "cited_scopes": cited_nonnull_scopes,
                                },
                            )
                        )
                        break

                if retrieval_result.query_plan.asker_scope is None:
                    # Asker scope unknown: statement must state the cited scope unless already mentioned
                    for cs in cited_nonnull_scopes:
                        cs_low = cs.lower()
                        cs_tok = cs_low[:-1] if len(cs_low) > 3 and cs_low.endswith("s") else cs_low
                        if cs_low not in ac.statement.lower() and cs_tok not in ac.statement.lower():
                            findings.append(
                                Finding(
                                    check="RULE",
                                    finding_type="SCOPE_OMITTED",
                                    severity="WARNING",
                                    source="code",
                                    answer_claim_id=ac.answer_claim_id,
                                    message=(
                                        f"Asker scope is unknown and statement omits cited scope {cs!r}."
                                    ),
                                    detail={
                                        "cited_scope": cs,
                                        "statement": ac.statement,
                                    },
                                )
                            )
                            break

        # 4. NEGATION agreement
        if records:
            stmt_neg = _negation_count(ac.statement) > 0
            any_agree = any(
                stmt_neg == (_negation_count(f"{r.claim.quote} {r.claim.claim_text}") > 0)
                for r in records
            )
            if not any_agree:
                findings.append(
                    Finding(
                        check="RULE",
                        finding_type="NLI_CONTRADICTION",
                        severity="ERROR",
                        source="code",
                        answer_claim_id=ac.answer_claim_id,
                        ledger_claim_id=(
                        str(records[0].claim.claim_id) if len(records) == 1 else None
                    ),
                        message=(
                            "Negation polarity mismatch between draft statement and cited ledger quote."
                        ),
                        detail={
                            "statement_has_negation": stmt_neg,
                            "statement": ac.statement,
                            "source_quotes": [r.claim.quote for r in records],
                        },
                    )
                )

        # 5. WINNER_DECLARED
        winner_matches = _WINNER_PHRASES_RE.findall(ac.statement)
        if winner_matches:
            findings.append(
                Finding(
                    check="RULE",
                    finding_type="WINNER_DECLARED",
                    severity="ERROR",
                    source="code",
                    answer_claim_id=ac.answer_claim_id,
                    message=(
                        f"Draft must not choose a winner or declare currency/supersession verdict ({winner_matches!r})."
                    ),
                    detail={"matched_phrases": winner_matches, "statement": ac.statement},
                )
            )
        elif re.search(r"\b(?:supersedes|superseded|replaces|replaced)\b", ac.statement, re.IGNORECASE):
            # Allowed only when quoting a real supersession link in conflict_note OR a supersedes_document ledger claim
            is_supersession_claim = any(
                r.claim.predicate in {"supersedes_document", "supersedes_clause", "modifies_document"}
                for r in records
            )
            if not _statement_quotes_existing_link(ac, retrieval_result) and not is_supersession_claim:
                findings.append(
                    Finding(
                        check="RULE",
                        finding_type="WINNER_DECLARED",
                        severity="ERROR",
                        source="code",
                        answer_claim_id=ac.answer_claim_id,
                        message="Draft used supersession verdict phrasing outside a grounded conflict_note.",
                        detail={"statement": ac.statement},
                    )
                )

        # 6. NOT_ATOMIC
        if _is_compound_statement(ac.statement):
            findings.append(
                Finding(
                    check="RULE",
                    finding_type="NOT_ATOMIC",
                    severity="WARNING",
                    source="code",
                    answer_claim_id=ac.answer_claim_id,
                    message="Statement appears compound; each claim should express one atomic fact.",
                    detail={"statement": ac.statement},
                )
            )

        # 7. INJECTION_SUSPECT
        inj_hits = _INJECTION_PATTERNS_RE.findall(f"{ac.statement} {ac.value}")
        stmt_urls = set(_URL_RE.findall(f"{ac.statement} {ac.value}"))
        source_text_all = " ".join(f"{r.claim.quote} {r.claim.claim_text}" for r in records)
        ungrounded_urls = sorted(u for u in stmt_urls if u not in source_text_all)
        if inj_hits or ungrounded_urls:
            findings.append(
                Finding(
                    check="RULE",
                    finding_type="INJECTION_SUSPECT",
                    severity="WARNING",
                    source="code",
                    answer_claim_id=ac.answer_claim_id,
                    message="Statement contains prompt-injection phrasing or URLs absent from sources.",
                    detail={
                        "injection_matches": inj_hits,
                        "ungrounded_urls": ungrounded_urls,
                    },
                )
            )

    return findings
