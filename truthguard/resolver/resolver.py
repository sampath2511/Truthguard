"""Step 5 TruthGuard Resolver executing the deterministic Authority Calculus over Postgres."""

from __future__ import annotations

import logging
import time
from datetime import date
from typing import Optional

from sqlalchemy.orm import Session

from truthguard.critic.schemas import CheckedAnswer, CheckedAnswerStatus
from truthguard.ledger.db import get_session
from truthguard.ledger.models import Claim, ResolverRun
from truthguard.resolver.config import DEFAULT_AUTHORITY_TIER, RULE_ORDER
from truthguard.resolver.rules import (
    apply_date_rule,
    apply_status_rule,
    resolve_key_claims,
)
from truthguard.resolver.schemas import (
    Candidate,
    FinalResolvedClaim,
    OverallResolutionStatus,
    Resolution,
    ResolvedAnswer,
)
from truthguard.retrieval.ledger_pull import PulledClaimRecord, ledger_pull
from truthguard.retrieval.query_analysis import (
    is_structural_meta_predicate,
    parse_as_of_date,
    query_asks_meta_relation,
)
from truthguard.synthesis.schemas import DraftAnswer

logger = logging.getLogger(__name__)


def _to_candidate(rec: PulledClaimRecord) -> Candidate:
    cl: Claim = rec.claim
    return Candidate(
        claim_id=str(cl.claim_id),
        claim_text=cl.claim_text,
        subject=cl.subject,
        attribute=cl.predicate,
        value=cl.value,
        unit=cl.unit,
        scope=cl.scope,
        authority_tier=cl.authority_tier if cl.authority_tier is not None else DEFAULT_AUTHORITY_TIER,
        effective_from=cl.effective_from,
        effective_to=cl.effective_to,
        status=cl.status,
        review_state=cl.review_state,
        doc_id=str(cl.doc_id),
        doc_title=rec.doc_title,
        doc_type=rec.doc_type,
        doc_effective_date=rec.doc_effective_date,
        doc_issue_date=rec.doc_issue_date,
        quote=cl.quote,
    )


def _normalize_input(
    checked_or_draft: CheckedAnswer | DraftAnswer,
    as_of_override: Optional[date | str],
    scope_override: Optional[str],
) -> tuple[CheckedAnswer, date, Optional[str]]:
    if isinstance(checked_or_draft, CheckedAnswer):
        ca = checked_or_draft
    elif isinstance(checked_or_draft, DraftAnswer):
        ca_status: CheckedAnswerStatus = (
            "NO_EVIDENCE" if checked_or_draft.status == "NO_EVIDENCE" else "CLEAN"
        )
        ca = CheckedAnswer(
            question=checked_or_draft.question,
            as_of=checked_or_draft.as_of,
            asker_scope=checked_or_draft.asker_scope,
            final_draft=checked_or_draft,
            status=ca_status,
            llm_info=checked_or_draft.llm_info,
        )
    else:
        raise TypeError("Expected CheckedAnswer or DraftAnswer.")

    resolved_as_of = parse_as_of_date(as_of_override if as_of_override is not None else ca.as_of)
    if scope_override is not None:
        clean_scope = scope_override.strip() if scope_override.strip() else None
    else:
        clean_scope = ca.asker_scope.strip() if ca.asker_scope and ca.asker_scope.strip() else None
    return ca, resolved_as_of, clean_scope


def _gather_keys_to_resolve(ca: CheckedAnswer) -> list[tuple[str, str]]:
    """Collect deduplicated (subject, attribute) keys from final_draft claims + query_plan_keys."""
    keys: list[tuple[str, str]] = []
    seen_lower: set[tuple[str, str]] = set()
    asks_meta = query_asks_meta_relation(ca.question)

    def _add(pair: Optional[tuple[str, str]]) -> None:
        if not pair:
            return
        s, a = (pair[0] or "").strip(), (pair[1] or "").strip()
        if not s or not a:
            return
        if not asks_meta and is_structural_meta_predicate(a):
            return
        low = (s.lower(), a.lower())
        if low not in seen_lower:
            seen_lower.add(low)
            keys.append((s, a))

    for ac in ca.final_draft.claims:
        if ac.ledger_key:
            _add(ac.ledger_key)
        else:
            for sid in ac.source_ids:
                ev = ca.final_draft.evidence.get(sid)
                if ev:
                    _add((ev.subject, ev.attribute))

    for pair in ca.query_plan_keys:
        _add(pair)

    return keys


def _persist_resolver_run(
    session: Session,
    resolved: ResolvedAnswer,
) -> Optional[str]:
    """Optionally append one immutable ResolverRun audit row (never edits ledger tables)."""
    run_row = ResolverRun(
        question=resolved.question,
        as_of=resolved.as_of,
        asker_scope=resolved.asker_scope,
        overall_status=resolved.overall_status,
        report=resolved.model_dump(mode="json"),
    )
    session.add(run_row)
    session.commit()
    session.refresh(run_row)
    return str(run_row.id)


def _resolve_with_session(
    checked_answer: CheckedAnswer | DraftAnswer,
    db_session: Session,
    *,
    as_of: Optional[date | str] = None,
    asker_scope: Optional[str] = None,
    persist_run: bool = False,
) -> ResolvedAnswer:
    t_total_start = time.perf_counter()
    ca, eff_as_of, eff_scope = _normalize_input(checked_answer, as_of, asker_scope)

    timings: dict[str, float] = {rule: 0.0 for rule in RULE_ORDER}

    if ca.status == "NO_EVIDENCE":
        timings["total_ms"] = round((time.perf_counter() - t_total_start) * 1000.0, 3)
        logger.info(
            "Resolver short-circuited with NO_EVIDENCE (question=%r, total_ms=%.2f)",
            ca.question,
            timings["total_ms"],
        )
        ans = ResolvedAnswer(
            question=ca.question,
            as_of=eff_as_of,
            asker_scope=eff_scope,
            resolutions=[],
            final_claims=[],
            unresolved_keys=[],
            checked_answer_status=ca.status,
            critic_unresolved_findings=[],
            overall_status="NO_EVIDENCE",
            timings=timings,
        )
        if persist_run:
            ans.run_id = _persist_resolver_run(db_session, ans)
        return ans

    keys = _gather_keys_to_resolve(ca)
    resolutions: list[Resolution] = []
    final_claims: list[FinalResolvedClaim] = []
    unresolved_keys: list[tuple[str, str]] = []

    for key in keys:
        pulled = ledger_pull(
            keys=[key],
            as_of=eff_as_of,
            include_inactive=True,
            session=db_session,
            expand_canonical=False,
        )
        candidates = [_to_candidate(rec) for rec in pulled.claims]
        linked_raw = [_to_candidate(rec) for rec in pulled.linked_claims]
        linked_status_ok, _, _ = apply_status_rule(linked_raw)
        linked_in_force, _, _ = apply_date_rule(linked_status_ok, eff_as_of)

        res, key_timings = resolve_key_claims(
            ledger_key=key,
            candidates=candidates,
            links=pulled.links,
            as_of=eff_as_of,
            asker_scope=eff_scope,
            external_candidates=linked_in_force,
        )
        for rname, ms in key_timings.items():
            timings[rname] = round(timings.get(rname, 0.0) + ms, 3)
        logger.info(
            "Resolved key (%s, %s): outcome=%s winner=%s eliminations=%d rule_ms=%s",
            key[0],
            key[1],
            res.outcome,
            res.winner.claim_id if res.winner else None,
            len(res.eliminated),
            key_timings,
        )
        resolutions.append(res)

        if res.outcome == "RESOLVED" and res.winner is not None:
            final_claims.append(
                FinalResolvedClaim(
                    ledger_key=res.ledger_key,
                    statement=res.winner.claim_text or res.winner.quote,
                    value=res.winner.value,
                    unit=res.winner.unit,
                    source_claim_id=res.winner.claim_id,
                    doc_id=res.winner.doc_id,
                    doc_title=res.winner.doc_title,
                    authority_tier=res.winner.authority_tier,
                    scope=res.winner.scope,
                    explanation=res.explanation,
                )
            )
        else:
            unresolved_keys.append(res.ledger_key)

    copied_findings = list(ca.unresolved_findings) if ca.status == "UNRESOLVED" else []

    resolved_claim_ids: set[str] = set()
    resolved_doc_titles: set[str] = set()
    for res in resolutions:
        if res.outcome == "RESOLVED" and res.winner is not None:
            resolved_claim_ids.add(res.winner.claim_id)
            resolved_doc_titles.add(res.winner.doc_title)
            for c in res.corroborating:
                resolved_claim_ids.add(c.claim_id)
                resolved_doc_titles.add(c.doc_title)

    blocking_unresolved_keys: list[tuple[str, str]] = []
    for res in resolutions:
        if res.outcome == "RESOLVED":
            continue
        is_pure_scope_mismatch = (
            res.outcome == "NO_APPLICABLE_CLAIM"
            and eff_scope is not None
            and len(res.eliminated) > 0
            and all(e.reason_code == "SCOPE_MISMATCH" for e in res.eliminated)
        )
        is_cross_key_migrated = (
            res.outcome == "NO_APPLICABLE_CLAIM"
            and len(res.eliminated) > 0
            and all(
                e.reason_code == "SUPERSEDED"
                and (
                    e.beaten_by in resolved_claim_ids
                    or (e.beaten_by_doc_title or "") in resolved_doc_titles
                )
                for e in res.eliminated
            )
        )
        if not (is_pure_scope_mismatch or is_cross_key_migrated):
            blocking_unresolved_keys.append(res.ledger_key)

    unresolved_keys = blocking_unresolved_keys

    if not resolutions:
        overall_status: OverallResolutionStatus = (
            "NEEDS_REVIEW" if copied_findings else "NO_EVIDENCE"
        )
    elif len(final_claims) == 0:
        overall_status = "NEEDS_REVIEW"
    elif len(blocking_unresolved_keys) > 0 or ca.status == "UNRESOLVED":
        overall_status = "PARTIAL"
    else:
        overall_status = "RESOLVED"

    timings["total_ms"] = round((time.perf_counter() - t_total_start) * 1000.0, 3)
    logger.info(
        "Resolver finished: overall_status=%s resolved=%d/%d critic_status=%s timings=%s",
        overall_status,
        len(final_claims),
        len(resolutions),
        ca.status,
        timings,
    )

    ans = ResolvedAnswer(
        question=ca.question,
        as_of=eff_as_of,
        asker_scope=eff_scope,
        resolutions=resolutions,
        final_claims=final_claims,
        unresolved_keys=unresolved_keys,
        checked_answer_status=ca.status,
        critic_unresolved_findings=copied_findings,
        overall_status=overall_status,
        timings=timings,
    )
    if persist_run:
        ans.run_id = _persist_resolver_run(db_session, ans)
    return ans


def resolve(
    checked_answer: CheckedAnswer | DraftAnswer,
    db_session: Session | None = None,
    as_of: Optional[date | str] = None,
    asker_scope: Optional[str] = None,
    persist_run: bool = False,
) -> ResolvedAnswer:
    """Resolve every relevant ledger key in CheckedAnswer/DraftAnswer via the Authority Calculus.

    Pure deterministic code (zero LLM calls, zero ledger mutations).
    """
    if db_session is not None:
        return _resolve_with_session(
            checked_answer=checked_answer,
            db_session=db_session,
            as_of=as_of,
            asker_scope=asker_scope,
            persist_run=persist_run,
        )
    with get_session() as owned:
        return _resolve_with_session(
            checked_answer=checked_answer,
            db_session=owned,
            as_of=as_of,
            asker_scope=asker_scope,
            persist_run=persist_run,
        )
