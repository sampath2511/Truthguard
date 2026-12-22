"""Bounded Synthesizer <-> Critic verification loop with deterministic final cleanup."""

from __future__ import annotations

import logging
from datetime import date
from typing import Any, Optional

from sqlalchemy.orm import Session

from truthguard.critic.config import CriticSettings, get_critic_settings
from truthguard.critic.critic import compute_per_claim_status, critique
from truthguard.critic.schemas import (
    CheckedAnswer,
    CheckedAnswerStatus,
    ClaimReviewStatus,
    CriticRoundRecord,
    CriticStats,
    Finding,
    RemovedClaimRecord,
    finding_to_synth_feedback,
)
from truthguard.ledger.db import get_session
from truthguard.ledger.models import CriticRun
from truthguard.retrieval.retriever import RetrievalResult, retrieve
from truthguard.synthesis.schemas import DraftAnswer
from truthguard.synthesis.synthesizer import MAX_ROUNDS, synthesize

logger = logging.getLogger(__name__)

# Errors proving a specific answer claim is factually/citably wrong -> stripped after last round.
_REMOVABLE_ERROR_TYPES = {
    "CITATION_INVALID",
    "NUMERIC_MISMATCH",
    "UNIT_MISMATCH",
    "DATE_MISMATCH",
    "UNSUPPORTED_FLAG",
    "NLI_CONTRADICTION",
}


def _aggregate_stats(rounds: list[CriticRoundRecord]) -> CriticStats:
    total_nli = sum(r.report.stats.nli_pairs for r in rounds)
    total_border = sum(r.report.stats.borderline_pairs for r in rounds)
    total_llm = sum(r.report.stats.llm_calls for r in rounds)
    total_cache = sum(r.report.stats.cache_hits for r in rounds)
    by_purpose: dict[str, int] = {}
    dur: dict[str, float] = {}
    for r in rounds:
        for k, v in r.report.stats.llm_calls_by_purpose.items():
            by_purpose[k] = by_purpose.get(k, 0) + v
        for k, v in r.report.stats.duration_ms.items():
            dur[k] = round(dur.get(k, 0.0) + v, 2)
    return CriticStats(
        nli_pairs=total_nli,
        borderline_pairs=total_border,
        llm_calls=total_llm,
        llm_calls_by_purpose=by_purpose,
        cache_hits=total_cache,
        duration_ms=dur,
    )


def _apply_final_cleanup(
    last_draft: DraftAnswer,
    last_report: CriticRoundRecord,
) -> tuple[
    DraftAnswer,
    list[RemovedClaimRecord],
    list[Finding],
    dict[str, ClaimReviewStatus],
    CheckedAnswerStatus,
]:
    """Deterministically remove provably wrong claims and compute CheckedAnswer status."""
    rep = last_report.report
    kept_claims = []
    removed_claims: list[RemovedClaimRecord] = []
    removed_ids: set[str] = set()

    for ac in last_draft.claims:
        aid = ac.answer_claim_id
        ac_findings = [f for f in rep.findings if f.answer_claim_id == aid]
        removable_errors = [
            f
            for f in ac_findings
            if f.severity == "ERROR" and f.finding_type in _REMOVABLE_ERROR_TYPES
        ]
        if removable_errors:
            removed_ids.add(aid)
            removed_claims.append(
                RemovedClaimRecord(
                    claim=ac,
                    reasons=[f.message for f in removable_errors],
                    findings=removable_errors,
                )
            )
        else:
            kept_claims.append(ac)

    final_draft = last_draft.model_copy(update={"claims": kept_claims})
    if len(kept_claims) == 0 and last_draft.status == "DRAFT":
        final_draft = final_draft.model_copy(
            update={
                "status": "NO_EVIDENCE",
                "abstain_reason": (
                    "All proposed answer claims were removed during Critic verification."
                ),
            }
        )

    # Unresolved findings = non-removed ERRORs + NLI_BORDERLINE warnings across kept claims & draft overall
    unresolved_findings: list[Finding] = []
    remaining_warnings: list[Finding] = []
    for f in rep.findings:
        if f.answer_claim_id and f.answer_claim_id in removed_ids:
            continue
        if f.severity == "ERROR" or f.finding_type == "NLI_BORDERLINE":
            unresolved_findings.append(f)
        elif f.severity == "WARNING":
            remaining_warnings.append(f)

    kept_unsupported = [aid for aid in rep.unsupported_claims if aid not in removed_ids]
    final_per_claim_status = compute_per_claim_status(
        final_draft,
        [f for f in rep.findings if not f.answer_claim_id or f.answer_claim_id not in removed_ids],
        kept_unsupported,
    )

    if final_draft.status == "NO_EVIDENCE" or len(final_draft.claims) == 0:
        overall_status: CheckedAnswerStatus = (
            "UNRESOLVED"
            if any(f.finding_type == "FALSE_ABSTAIN" and f.severity == "ERROR" for f in unresolved_findings)
            else "NO_EVIDENCE"
        )
    elif (
        any(s in {"failed", "unresolved"} for s in final_per_claim_status.values())
        or len(unresolved_findings) > 0
    ):
        overall_status = "UNRESOLVED"
    elif removed_claims or remaining_warnings or any(
        s == "warning" for s in final_per_claim_status.values()
    ):
        overall_status = "WARNINGS"
    else:
        overall_status = "CLEAN"

    return (
        final_draft,
        removed_claims,
        unresolved_findings,
        final_per_claim_status,
        overall_status,
    )


def _run_with_session(
    db: Session,
    question: str,
    as_of: Optional[date | str] = None,
    asker_scope: Optional[str] = None,
    top_k: int = 10,
    synthesizer_client: Any | None = None,
    critic_client: Any | None = None,
    settings: Optional[CriticSettings] = None,
    persist_run: bool = True,
) -> CheckedAnswer:
    cfg = settings or get_critic_settings()

    retrieval_result: RetrievalResult = retrieve(
        question=question,
        as_of=as_of,
        asker_scope=asker_scope,
        top_k=top_k,
        session=db,
    )

    rounds: list[CriticRoundRecord] = []
    critic_llm_calls_used = 0

    current_draft = synthesize(
        retrieval_result=retrieval_result,
        round=1,
        client=synthesizer_client,
        use_cache=(synthesizer_client is None),
        session=db,
    )
    current_report = critique(
        draft=current_draft,
        retrieval_result=retrieval_result,
        db_session=db,
        round=1,
        client=critic_client,
        llm_calls_used=critic_llm_calls_used,
        settings=cfg,
    )
    critic_llm_calls_used += current_report.stats.llm_calls
    rounds.append(CriticRoundRecord(round=1, draft=current_draft, report=current_report))

    while (
        len(rounds) < MAX_ROUNDS
        and not current_report.passed
        and (
            current_draft.status == "DRAFT"
            or any(f.finding_type == "FALSE_ABSTAIN" for f in current_report.findings)
        )
    ):
        next_round = len(rounds) + 1
        feedback = [
            finding_to_synth_feedback(f)
            for f in current_report.findings
            if f.severity in {"ERROR", "WARNING"}
        ]
        extra_ids = sorted(
            {
                f.ledger_claim_id
                for f in current_report.findings
                if f.finding_type == "MISSED_CONFLICT" and f.ledger_claim_id
            }
        )
        current_draft = synthesize(
            retrieval_result=retrieval_result,
            round=next_round,
            previous_draft=current_draft,
            critic_findings=feedback,
            client=synthesizer_client,
            use_cache=(synthesizer_client is None),
            extra_evidence_claim_ids=extra_ids or None,
            session=db,
        )
        current_report = critique(
            draft=current_draft,
            retrieval_result=retrieval_result,
            db_session=db,
            round=next_round,
            client=critic_client,
            llm_calls_used=critic_llm_calls_used,
            settings=cfg,
        )
        critic_llm_calls_used += current_report.stats.llm_calls
        rounds.append(
            CriticRoundRecord(round=next_round, draft=current_draft, report=current_report)
        )

    last_rec = rounds[-1]
    (
        final_draft,
        removed_claims,
        unresolved_findings,
        final_per_claim_status,
        overall_status,
    ) = _apply_final_cleanup(last_rec.draft, last_rec)

    agg_stats = _aggregate_stats(rounds)
    run_id_str: Optional[str] = None
    if persist_run:
        run_row = CriticRun(
            question=retrieval_result.query_plan.original_question,
            as_of=retrieval_result.query_plan.as_of,
            asker_scope=retrieval_result.query_plan.asker_scope,
            status=overall_status,
            rounds=len(rounds),
            llm_calls=agg_stats.llm_calls,
            report=last_rec.report.model_dump(mode="json"),
            final_draft=final_draft.model_dump(mode="json"),
        )
        db.add(run_row)
        db.commit()
        db.refresh(run_row)
        run_id_str = str(run_row.id)

    return CheckedAnswer(
        run_id=run_id_str,
        question=retrieval_result.query_plan.original_question,
        as_of=retrieval_result.query_plan.as_of,
        asker_scope=retrieval_result.query_plan.asker_scope,
        final_draft=final_draft,
        rounds=rounds,
        unresolved_findings=unresolved_findings,
        removed_claims=removed_claims,
        status=overall_status,
        per_claim_status=final_per_claim_status,
        conflict_set=last_rec.report.conflict_set,
        borderline_cases=last_rec.report.borderline_cases,
        query_plan_keys=[
            (lk.subject, lk.attribute)
            for lk in retrieval_result.query_plan.candidate_keys
        ],
        stats=agg_stats,
        llm_info=final_draft.llm_info,
    )


def run_checked_answer(
    question: str,
    as_of: Optional[date | str] = None,
    asker_scope: Optional[str] = None,
    top_k: int = 10,
    synthesizer_client: Any | None = None,
    critic_client: Any | None = None,
    session: Session | None = None,
    settings: Optional[CriticSettings] = None,
    persist_run: bool = True,
) -> CheckedAnswer:
    """Execute retrieve -> synthesize -> critique loop (max MAX_ROUNDS) and persist audit log."""
    if session is not None:
        return _run_with_session(
            db=session,
            question=question,
            as_of=as_of,
            asker_scope=asker_scope,
            top_k=top_k,
            synthesizer_client=synthesizer_client,
            critic_client=critic_client,
            settings=settings,
            persist_run=persist_run,
        )
    with get_session() as owned:
        return _run_with_session(
            db=owned,
            question=question,
            as_of=as_of,
            asker_scope=asker_scope,
            top_k=top_k,
            synthesizer_client=synthesizer_client,
            critic_client=critic_client,
            settings=settings,
            persist_run=persist_run,
        )
