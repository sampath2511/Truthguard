"""Pydantic v2 schemas for the TruthGuard Synthesizer."""

from __future__ import annotations

from datetime import date, datetime, timezone
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, field_validator

from truthguard.llm_provider import LLMInfo


class AnswerClaim(BaseModel):
    """A single atomic synthesized claim grounded to one or more ledger claims."""

    answer_claim_id: str
    statement: str
    ledger_key: Optional[tuple[str, str]] = None
    value: str
    unit: Optional[str] = None
    kind: Literal["fact", "conflict_note", "scope_note"] = "fact"
    source_ids: list[str] = Field(min_length=1)

    @field_validator("ledger_key", mode="before")
    @classmethod
    def _coerce_ledger_key(cls, val: Any) -> Optional[tuple[str, str]]:
        if val is None:
            return None
        if isinstance(val, dict):
            subj = val.get("subject")
            attr = val.get("attribute")
            if subj and attr:
                return (str(subj), str(attr))
            return None
        if isinstance(val, (list, tuple)) and len(val) == 2:
            return (str(val[0]), str(val[1]))
        return None


class EvidenceRecord(BaseModel):
    """Compact ledger claim provenance record packaged into DraftAnswer.evidence."""

    claim_id: str
    text: str
    subject: str
    attribute: str
    value: str
    unit: Optional[str] = None
    scope: Optional[str] = None
    doc_title: str
    page: int
    quote: str
    start_char: int
    end_char: int
    authority_tier: Optional[int] = None
    status: str = "approved"
    effective_from: Optional[date] = None
    effective_to: Optional[date] = None
    effective_window: str = "open-ended"


class DroppedClaimLog(BaseModel):
    """Audit record for a proposed answer claim rejected by code verification."""

    raw_claim: dict[str, Any]
    reason: str
    detail: str = ""


class CriticFinding(BaseModel):
    """Feedback item produced by the Critic (Step 4) for draft revision."""

    finding_type: Literal[
        "UNSUPPORTED",
        "CONFLICT",
        "NUMERIC_MISMATCH",
        "BAD_CITATION",
        "OTHER",
    ]
    answer_claim_id: Optional[str] = None
    message: str


class DraftAnswer(BaseModel):
    """Structured output returned by the TruthGuard Synthesizer."""

    question: str
    as_of: date
    asker_scope: Optional[str] = None
    round: int = 1
    status: Literal["DRAFT", "NO_EVIDENCE"]
    claims: list[AnswerClaim] = Field(default_factory=list)
    abstain_reason: Optional[str] = None
    dropped: list[DroppedClaimLog] = Field(default_factory=list)
    evidence: dict[str, EvidenceRecord] = Field(default_factory=dict)
    model: str
    provider: str
    llm_info: Optional[LLMInfo] = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
