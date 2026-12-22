"""Check 5: Deterministic Unsupported Claim Flag."""

from __future__ import annotations

from truthguard.critic.checks.citation_check import CitationCheckOutput
from truthguard.critic.schemas import Finding
from truthguard.synthesis.schemas import DraftAnswer


def run_unsupported_check(
    draft: DraftAnswer, citation_out: CitationCheckOutput
) -> tuple[list[Finding], list[str]]:
    """Flag any answer claim that cites no sources or has zero valid cited sources."""
    findings: list[Finding] = []
    unsupported_claims: list[str] = []

    for ac in draft.claims:
        valid_ids = citation_out.valid_sources_by_answer.get(ac.answer_claim_id, [])
        if not ac.source_ids or len(valid_ids) == 0:
            unsupported_claims.append(ac.answer_claim_id)
            reason = (
                "Answer claim has no source citations."
                if not ac.source_ids
                else "Every source cited by this answer claim failed Check 4 (Citation Check)."
            )
            findings.append(
                Finding(
                    check="UNSUPPORTED",
                    finding_type="UNSUPPORTED_FLAG",
                    severity="ERROR",
                    source="code",
                    answer_claim_id=ac.answer_claim_id,
                    message=reason,
                    detail={
                        "source_ids": list(ac.source_ids),
                        "valid_source_ids": valid_ids,
                        "statement": ac.statement,
                    },
                )
            )

    return findings, unsupported_claims
