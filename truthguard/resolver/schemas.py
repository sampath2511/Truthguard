"""Pydantic v2 schemas for Step 5 TruthGuard Resolver (Authority Calculus)."""

from __future__ import annotations

from datetime import date, datetime, timezone
from typing import Literal, Optional

from pydantic import BaseModel, Field

from truthguard.critic.schemas import CheckedAnswerStatus, Finding

ReasonCode = Literal[
    "NOT_APPROVED",
    "NOT_YET_IN_FORCE",
    "EXPIRED",
    "SCOPE_MISMATCH",
    "SUPERSEDED",
    "LOWER_AUTHORITY",
    "OLDER_SAME_TIER",
]

RuleName = Literal[
    "STATUS",
    "DATE",
    "SCOPE",
    "SUPERSESSION",
    "AUTHORITY",
    "RECENCY",
]

ResolutionOutcome = Literal[
    "RESOLVED",
    "NEEDS_REVIEW",
    "NO_APPLICABLE_CLAIM",
    "SCOPE_UNRESOLVED",
]

OverallResolutionStatus = Literal[
    "RESOLVED",
    "PARTIAL",
    "NEEDS_REVIEW",
    "NO_EVIDENCE",
]


class Candidate(BaseModel):
    """Direct ledger claim record evaluated by the deterministic Authority Calculus."""

    claim_id: str
    claim_text: str = ""
    subject: str = ""
    attribute: str = ""
    value: str
    unit: Optional[str] = None
    scope: Optional[str] = None
    authority_tier: Optional[int] = None
    effective_from: Optional[date] = None
    effective_to: Optional[date] = None
    status: str
    review_state: str = "auto_accepted"
    doc_id: str
    doc_title: str
    doc_type: Optional[str] = None
    doc_effective_date: Optional[date] = None
    doc_issue_date: Optional[date] = None
    quote: str


class Elimination(BaseModel):
    """Record of one eliminated candidate, naming the rule, reason code, and winning beater."""

    claim_id: str
    value: Optional[str] = None
    unit: Optional[str] = None
    doc_title: str = ""
    authority_tier: Optional[int] = None
    reason_code: ReasonCode
    rule: RuleName
    message: str
    beaten_by: Optional[str] = None
    beaten_by_doc_title: Optional[str] = None


class DisagreeingLowerTier(BaseModel):
    """In-force approved lower-authority claim that disagrees with the winning source."""

    candidate: Candidate
    reason: str


class RuleStep(BaseModel):
    """Single rule evaluation step inside a key's deterministic rule trail."""

    rule: RuleName
    candidates_before: int
    candidates_after: int
    eliminated_count: int = 0
    note: str = ""


class FinalResolvedClaim(BaseModel):
    """Resolved claim built purely from the winning ledger claim's stored data."""

    ledger_key: tuple[str, str]
    statement: str
    value: str
    unit: Optional[str] = None
    source_claim_id: str
    doc_id: str
    doc_title: str
    authority_tier: Optional[int] = None
    scope: Optional[str] = None
    explanation: str


class Resolution(BaseModel):
    """Complete deterministic resolution result for one (subject, attribute) ledger key."""

    ledger_key: tuple[str, str]
    outcome: ResolutionOutcome
    winner: Optional[Candidate] = None
    corroborating: list[Candidate] = Field(default_factory=list)
    remaining_candidates: list[Candidate] = Field(default_factory=list)
    scope_options: list[str] = Field(default_factory=list)
    eliminated: list[Elimination] = Field(default_factory=list)
    disagreeing_lower_tier: list[DisagreeingLowerTier] = Field(default_factory=list)
    rule_trail: list[RuleStep] = Field(default_factory=list)
    explanation: str
    needs_review_reason: Optional[str] = None


class ResolvedAnswer(BaseModel):
    """End-to-end deterministic Step 5 Resolver output paired with Critic findings and timings."""

    run_id: Optional[str] = None
    question: str
    as_of: date
    asker_scope: Optional[str] = None
    resolutions: list[Resolution] = Field(default_factory=list)
    final_claims: list[FinalResolvedClaim] = Field(default_factory=list)
    unresolved_keys: list[tuple[str, str]] = Field(default_factory=list)
    checked_answer_status: CheckedAnswerStatus
    critic_unresolved_findings: list[Finding] = Field(default_factory=list)
    overall_status: OverallResolutionStatus
    timings: dict[str, float] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
