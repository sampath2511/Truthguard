"""Pydantic v2 schemas for the TruthGuard Step 4 Red-Team Critic and CheckedAnswer loop."""

from __future__ import annotations

from datetime import date, datetime, timezone
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

from truthguard.llm_provider import LLMInfo
from truthguard.synthesis.schemas import AnswerClaim, CriticFinding, DraftAnswer

CheckName = Literal[
    "LEDGER_PULL",
    "NLI",
    "NUMERIC_DATE",
    "CITATION",
    "UNSUPPORTED",
    "RULE",
]

DeckCheckName = Literal[
    "LEDGER_PULL",
    "NLI",
    "NUMERIC_DATE",
    "CITATION",
    "UNSUPPORTED",
]

FindingType = Literal[
    "CITATION_INVALID",
    "NUMERIC_MISMATCH",
    "UNIT_MISMATCH",
    "DATE_MISMATCH",
    "NLI_CONTRADICTION",
    "NLI_BORDERLINE",
    "UNSUPPORTED_FLAG",
    "MISSED_CONFLICT",
    "SCOPE_MISMATCH",
    "SCOPE_OMITTED",
    "KEY_MISMATCH",
    "WINNER_DECLARED",
    "FALSE_ABSTAIN",
    "NOT_ATOMIC",
    "INJECTION_SUSPECT",
    "OTHER",
]

SeverityLevel = Literal["ERROR", "WARNING", "INFO"]
FindingSource = Literal["code", "nli", "llm_counter_query", "llm_judge"]
ClaimReviewStatus = Literal["verified", "warning", "unresolved", "failed"]
CheckStatus = Literal["pass", "warning", "fail"]
CheckedAnswerStatus = Literal["CLEAN", "WARNINGS", "UNRESOLVED", "NO_EVIDENCE"]


class Finding(BaseModel):
    """Single deterministic, NLI, or LLM-verified finding emitted by the Critic."""

    check: CheckName
    finding_type: FindingType
    severity: SeverityLevel
    source: FindingSource
    answer_claim_id: Optional[str] = None
    ledger_claim_id: Optional[str] = None
    message: str
    detail: dict[str, Any] = Field(default_factory=dict)


class CheckSummary(BaseModel):
    """Status and finding counts for one of the 5 deck checks."""

    check: DeckCheckName
    label: str
    status: CheckStatus
    errors: int = 0
    warnings: int = 0
    infos: int = 0


class ConflictClaimSummary(BaseModel):
    """Summary of a ledger claim on the same key/topic not cited by the draft."""

    claim_id: str
    doc_id: str
    doc_title: str
    subject: str
    attribute: str
    value: str
    unit: Optional[str] = None
    scope: Optional[str] = None
    status: str
    authority_tier: Optional[int] = None
    effective_from: Optional[date] = None
    effective_to: Optional[date] = None
    doc_issue_date: Optional[date] = None
    quote: str
    found_by: str
    supersession_links: list[str] = Field(default_factory=list)
    classification: Literal["ERROR_CONFLICT", "INFO_INACTIVE_OR_SCOPED"] = "ERROR_CONFLICT"
    reason: str = ""


class BorderlinePairRecord(BaseModel):
    """An NLI-borderline (answer claim, source quote) pair tracked for auditability."""

    answer_claim_id: str
    ledger_claim_id: str
    hypothesis: str
    premise: str
    entailment_score: float
    contradiction_score: float
    neutral_score: float
    judge_verdict: Optional[Literal["SUPPORTED", "CONTRADICTED", "NOT_ENOUGH_INFO"]] = None
    judge_quote: Optional[str] = None
    quote_verified: Optional[bool] = None
    reason: str = ""


class CriticStats(BaseModel):
    """Efficiency and timing telemetry for one Critic review pass."""

    nli_pairs: int = 0
    borderline_pairs: int = 0
    llm_calls: int = 0
    llm_calls_by_purpose: dict[str, int] = Field(default_factory=dict)
    cache_hits: int = 0
    duration_ms: dict[str, float] = Field(default_factory=dict)


class CriticReport(BaseModel):
    """Complete structured output from critiquing a single DraftAnswer round."""

    round: int
    passed: bool
    findings: list[Finding] = Field(default_factory=list)
    per_claim_status: dict[str, ClaimReviewStatus] = Field(default_factory=dict)
    checks: list[CheckSummary] = Field(default_factory=list)
    conflict_set: list[ConflictClaimSummary] = Field(default_factory=list)
    unsupported_claims: list[str] = Field(default_factory=list)
    borderline_cases: list[BorderlinePairRecord] = Field(default_factory=list)
    stats: CriticStats = Field(default_factory=CriticStats)


class CriticRoundRecord(BaseModel):
    """Single synthesis + critic round saved in CheckedAnswer.rounds."""

    round: int
    draft: DraftAnswer
    report: CriticReport


class RemovedClaimRecord(BaseModel):
    """Provably invalid claim stripped during deterministic post-critic cleanup."""

    claim: AnswerClaim
    reasons: list[str] = Field(default_factory=list)
    findings: list[Finding] = Field(default_factory=list)


class CheckedAnswer(BaseModel):
    """End-to-end result of retrieve -> synthesize -> critic loop (ready for Step 5 Resolver)."""

    run_id: Optional[str] = None
    question: str
    as_of: date
    asker_scope: Optional[str] = None
    final_draft: DraftAnswer
    rounds: list[CriticRoundRecord] = Field(default_factory=list)
    unresolved_findings: list[Finding] = Field(default_factory=list)
    removed_claims: list[RemovedClaimRecord] = Field(default_factory=list)
    status: CheckedAnswerStatus
    per_claim_status: dict[str, ClaimReviewStatus] = Field(default_factory=dict)
    conflict_set: list[ConflictClaimSummary] = Field(default_factory=list)
    borderline_cases: list[BorderlinePairRecord] = Field(default_factory=list)
    query_plan_keys: list[tuple[str, str]] = Field(default_factory=list)
    stats: CriticStats = Field(default_factory=CriticStats)
    llm_info: Optional[LLMInfo] = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


def finding_to_synth_feedback(finding: Finding) -> CriticFinding:
    """Translate a detailed Critic Finding into Synthesizer CriticFinding feedback."""
    ftype = finding.finding_type
    if ftype == "UNSUPPORTED_FLAG":
        mapped: Literal["UNSUPPORTED", "CONFLICT", "NUMERIC_MISMATCH", "BAD_CITATION", "OTHER"] = "UNSUPPORTED"
    elif ftype in {"MISSED_CONFLICT", "NLI_CONTRADICTION", "WINNER_DECLARED"}:
        mapped = "CONFLICT"
    elif ftype in {"NUMERIC_MISMATCH", "UNIT_MISMATCH", "DATE_MISMATCH"}:
        mapped = "NUMERIC_MISMATCH"
    elif ftype == "CITATION_INVALID":
        mapped = "BAD_CITATION"
    else:
        mapped = "OTHER"

    msg = finding.message
    if finding.finding_type == "MISSED_CONFLICT" and finding.ledger_claim_id:
        val = finding.detail.get("value", "")
        doc = finding.detail.get("doc_title", "")
        msg = (
            f"{finding.message} Include an atomic claim citing claim_id={finding.ledger_claim_id} "
            f"(value={val!r}, doc={doc!r}) without declaring a winner."
        )
    return CriticFinding(
        finding_type=mapped,
        answer_claim_id=finding.answer_claim_id,
        message=msg,
    )
