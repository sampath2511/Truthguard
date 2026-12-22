"""TruthGuard Step 4 Red-Team Critic orchestrator."""

from __future__ import annotations

import logging
import time
from typing import Any, Optional

from sqlalchemy.orm import Session

from truthguard.critic.checks.citation_check import run_citation_check
from truthguard.critic.checks.ledger_pull_check import (
    find_llm_counter_queries_with_status,
    run_ledger_pull_check,
)
from truthguard.critic.checks.nli_check import (
    judge_borderline_pairs_with_llm,
    run_nli_local_check,
)
from truthguard.critic.checks.numeric_date_check import run_numeric_date_check
from truthguard.critic.checks.rules import run_supplementary_rules
from truthguard.critic.checks.unsupported_check import run_unsupported_check
from truthguard.critic.config import (
    CriticSettings,
    get_critic_llm_client,
    get_critic_provider_and_model,
    get_critic_settings,
)
from truthguard.critic.schemas import (
    BorderlinePairRecord,
    CheckSummary,
    ClaimReviewStatus,
    CriticReport,
    CriticStats,
    DeckCheckName,
    Finding,
)
from truthguard.retrieval.retriever import RetrievalResult
from truthguard.synthesis.schemas import DraftAnswer

logger = logging.getLogger(__name__)

_DECK_CHECK_LABELS: list[tuple[DeckCheckName, str]] = [
    ("LEDGER_PULL", "1. Ledger Pull"),
    ("NLI", "2. NLI Check"),
    ("NUMERIC_DATE", "3. Numeric & Date"),
    ("CITATION", "4. Citation Check"),
    ("UNSUPPORTED", "5. Unsupported Flag"),
]


def _build_check_summaries(findings: list[Finding]) -> list[CheckSummary]:
    """Aggregate findings into the 5 deck check status tiles."""
    summaries: list[CheckSummary] = []
    for chk, label in _DECK_CHECK_LABELS:
        relevant = [f for f in findings if f.check == chk]
        errs = sum(1 for f in relevant if f.severity == "ERROR")
        warns = sum(1 for f in relevant if f.severity == "WARNING")
        infos = sum(1 for f in relevant if f.severity == "INFO")
        status = "fail" if errs > 0 else ("warning" if warns > 0 else "pass")
        summaries.append(
            CheckSummary(
                check=chk,
                label=label,
                status=status,
                errors=errs,
                warnings=warns,
                infos=infos,
            )
        )
    return summaries


def compute_per_claim_status(
    draft: DraftAnswer,
    findings: list[Finding],
    unsupported_claims: list[str],
) -> dict[str, ClaimReviewStatus]:
    """Compute final per-claim verification status with deterministic code checks taking precedence."""
    unsupported_set = set(unsupported_claims)
    statuses: dict[str, ClaimReviewStatus] = {}
    for ac in draft.claims:
        aid = ac.answer_claim_id
        ac_findings = [f for f in findings if f.answer_claim_id == aid]
        if aid in unsupported_set or any(f.severity == "ERROR" for f in ac_findings):
            statuses[aid] = "failed"
        elif any(f.finding_type == "NLI_BORDERLINE" for f in ac_findings):
            statuses[aid] = "unresolved"
        elif any(f.severity == "WARNING" for f in ac_findings):
            statuses[aid] = "warning"
        else:
            statuses[aid] = "verified"
    return statuses


def _elapsed_ms(t_start: float) -> float:
    return round((time.perf_counter() - t_start) * 1000, 2)


def _round2(val: float) -> float:
    return round(val, 2)


def critique(
    draft: DraftAnswer,
    retrieval_result: RetrievalResult,
    db_session: Session,
    round: int = 1,
    client: Any | None = None,
    llm_calls_used: int = 0,
    settings: Optional[CriticSettings] = None,
) -> CriticReport:
    """Audit a DraftAnswer across all 5 deck checks and supplementary rules without mutating ledger tables."""
    cfg = settings or get_critic_settings()
    duration_ms: dict[str, float] = {}
    findings: list[Finding] = []
    llm_calls_by_purpose: dict[str, int] = {}
    total_llm_calls_this_round = 0

    # --- 1. Cheap deterministic code checks: Check 4 -> Check 5 -> Check 3 ---
    t0 = time.perf_counter()
    citation_out = run_citation_check(draft, db_session)
    duration_ms["CITATION"] = _elapsed_ms(t0)
    findings.extend(citation_out.findings)

    t1 = time.perf_counter()
    unsupported_findings, unsupported_claims = run_unsupported_check(draft, citation_out)
    duration_ms["UNSUPPORTED"] = _elapsed_ms(t1)
    findings.extend(unsupported_findings)

    t2 = time.perf_counter()
    numeric_findings = run_numeric_date_check(
        draft,
        citation_out.valid_sources_by_answer,
        citation_out.db_records,
    )
    duration_ms["NUMERIC_DATE"] = _elapsed_ms(t2)
    findings.extend(numeric_findings)

    # --- 2. Check 2: Local NLI model (zero LLM calls) ---
    t3 = time.perf_counter()
    nli_local = run_nli_local_check(
        draft,
        citation_out.valid_sources_by_answer,
        citation_out.db_records,
        cfg,
    )
    duration_ms["NLI"] = _elapsed_ms(t3)
    findings.extend(nli_local.findings)

    # --- 3. Check 1: Ledger Pull + baseline counter-queries (code-only first) ---
    t4 = time.perf_counter()
    ledger_out = run_ledger_pull_check(
        draft=draft,
        retrieval_result=retrieval_result,
        db_session=db_session,
        cited_db_records=citation_out.db_records,
        llm_counter_queries=None,
    )
    duration_ms["LEDGER_PULL"] = _elapsed_ms(t4)
    findings.extend(ledger_out.findings)
    conflict_set = list(ledger_out.conflict_set)

    # --- 4. Supplementary deterministic RULES ---
    t5 = time.perf_counter()
    rule_findings = run_supplementary_rules(
        draft=draft,
        retrieval_result=retrieval_result,
        db_session=db_session,
        valid_sources_by_answer=citation_out.valid_sources_by_answer,
        cited_db_records=citation_out.db_records,
    )
    duration_ms["RULE"] = _elapsed_ms(t5)
    findings.extend(rule_findings)

    # --- 5. Optional LLM steps (only when mode=='hybrid', cap remaining, and needed) ---
    borderline_records: list[BorderlinePairRecord] = list(nli_local.borderline_pairs)

    def _remaining_budget() -> int:
        return max(0, cfg.max_llm_calls_per_run - (llm_calls_used + total_llm_calls_this_round))

    _, preferred_model = get_critic_provider_and_model()

    # 5a. LLM judge for borderline NLI pairs ONLY when borderline pairs exist
    if borderline_records:
        if cfg.llm_mode == "hybrid" and _remaining_budget() > 0:
            t_j = time.perf_counter()
            judge_findings, updated_recs, ok = judge_borderline_pairs_with_llm(
                borderline_records, llm_client=client, model=preferred_model
            )
            total_llm_calls_this_round += 1
            llm_calls_by_purpose["nli_judge"] = (
                llm_calls_by_purpose.get("nli_judge", 0) + 1
            )
            borderline_records = updated_recs
            findings.extend(judge_findings)
            if not ok:
                findings.append(
                    Finding(
                        check="NLI",
                        finding_type="OTHER",
                        severity="WARNING",
                        source="llm_judge",
                        message=(
                            "Optional Critic LLM borderline judge was unavailable; "
                            "continued with deterministic/NLI checks and kept borderline claims unresolved."
                        ),
                    )
                )
            duration_ms["NLI"] = _round2(
                duration_ms.get("NLI", 0.0) + _elapsed_ms(t_j)
            )
        else:
            reason_tag = (
                "CRITIC_LLM_MODE=off"
                if cfg.llm_mode == "off"
                else f"CRITIC_MAX_LLM_CALLS_PER_RUN={cfg.max_llm_calls_per_run} reached"
            )
            for rec in borderline_records:
                findings.append(
                    Finding(
                        check="NLI",
                        finding_type="NLI_BORDERLINE",
                        severity="WARNING",
                        source="nli",
                        answer_claim_id=rec.answer_claim_id,
                        ledger_claim_id=rec.ledger_claim_id,
                        message=f"NLI borderline pair ({reason_tag}); stays unresolved.",
                        detail={
                            "entailment_score": rec.entailment_score,
                            "contradiction_score": rec.contradiction_score,
                            "neutral_score": rec.neutral_score,
                            "premise": rec.premise,
                            "hypothesis": rec.hypothesis,
                        },
                    )
                )

    # 5b. LLM counter-queries ONLY when mode=='hybrid', draft has claims, and budget remains
    if (
        cfg.llm_mode == "hybrid"
        and draft.status == "DRAFT"
        and len(draft.claims) > 0
        and _remaining_budget() > 0
    ):
        t_cq = time.perf_counter()
        cited_keys = sorted(
            {
                (r.claim.subject, r.claim.predicate)
                for r in citation_out.db_records.values()
            }
            | {tuple(ac.ledger_key) for ac in draft.claims if ac.ledger_key}
        )
        phrases, cq_ok = find_llm_counter_queries_with_status(
            question=draft.question,
            cited_keys=cited_keys,  # type: ignore[arg-type]
            draft_statements=[ac.statement for ac in draft.claims],
            llm_client=client,
            model=preferred_model,
            max_queries=cfg.counter_query_max,
        )
        total_llm_calls_this_round += 1
        llm_calls_by_purpose["counter_query"] = (
            llm_calls_by_purpose.get("counter_query", 0) + 1
        )
        if not cq_ok:
            findings.append(
                Finding(
                    check="LEDGER_PULL",
                    finding_type="OTHER",
                    severity="WARNING",
                    source="llm_counter_query",
                    message=(
                        "Optional Critic LLM counter-query checks were unavailable; "
                        "continued with deterministic ledger and baseline counter-query checks."
                    ),
                )
            )
        elif phrases:
            # Re-evaluate ledger with validated LLM counter-query phrases; deduplicate new findings cleanly.
            existing_finding_keys = {
                (f.check, f.finding_type, f.ledger_claim_id)
                for f in findings
                if f.ledger_claim_id
            }
            existing_conflict_ids = {c.claim_id for c in conflict_set}
            cq_out = run_ledger_pull_check(
                draft=draft,
                retrieval_result=retrieval_result,
                db_session=db_session,
                cited_db_records=citation_out.db_records,
                llm_counter_queries=phrases,
            )
            for f in cq_out.findings:
                fkey = (f.check, f.finding_type, f.ledger_claim_id)
                if f.source == "llm_counter_query" and fkey not in existing_finding_keys:
                    findings.append(f)
                    existing_finding_keys.add(fkey)
            for c in cq_out.conflict_set:
                if c.found_by.startswith("llm_counter_query") and c.claim_id not in existing_conflict_ids:
                    conflict_set.append(c)
                    existing_conflict_ids.add(c.claim_id)
        duration_ms["LEDGER_PULL"] = _round2(
            duration_ms.get("LEDGER_PULL", 0.0) + _elapsed_ms(t_cq)
        )

    passed = not any(f.severity == "ERROR" for f in findings)
    per_claim_status = compute_per_claim_status(draft, findings, unsupported_claims)
    checks = _build_check_summaries(findings)
    stats = CriticStats(
        nli_pairs=nli_local.nli_pairs_count,
        borderline_pairs=len(borderline_records),
        llm_calls=total_llm_calls_this_round,
        llm_calls_by_purpose=llm_calls_by_purpose,
        cache_hits=nli_local.cache_hits,
        duration_ms=duration_ms,
    )
    logger.info(
        "Critic round=%d passed=%s errors=%d warnings=%d llm_calls=%d nli_pairs=%d",
        round,
        passed,
        sum(1 for f in findings if f.severity == "ERROR"),
        sum(1 for f in findings if f.severity == "WARNING"),
        stats.llm_calls,
        stats.nli_pairs,
    )

    return CriticReport(
        round=round,
        passed=passed,
        findings=findings,
        per_claim_status=per_claim_status,
        checks=checks,
        conflict_set=conflict_set,
        unsupported_claims=unsupported_claims,
        borderline_cases=borderline_records,
        stats=stats,
    )
