"""TruthGuard Step 5 Resolver package (100% deterministic Authority Calculus)."""

from truthguard.resolver.config import (
    AUTHORITY_TIER_NAMES,
    DEFAULT_AUTHORITY_TIER,
    DEFAULT_SUPERSESSION_MIN_CONFIDENCE,
    RULE_ORDER,
    effective_tier,
    get_supersession_min_confidence,
    tier_label,
    tier_name,
)
from truthguard.resolver.resolver import resolve
from truthguard.resolver.schemas import (
    Candidate,
    DisagreeingLowerTier,
    Elimination,
    FinalResolvedClaim,
    OverallResolutionStatus,
    ReasonCode,
    Resolution,
    ResolutionOutcome,
    ResolvedAnswer,
    RuleName,
    RuleStep,
)

__all__ = [
    "AUTHORITY_TIER_NAMES",
    "Candidate",
    "DEFAULT_AUTHORITY_TIER",
    "DEFAULT_SUPERSESSION_MIN_CONFIDENCE",
    "DisagreeingLowerTier",
    "Elimination",
    "FinalResolvedClaim",
    "OverallResolutionStatus",
    "RULE_ORDER",
    "ReasonCode",
    "Resolution",
    "ResolutionOutcome",
    "ResolvedAnswer",
    "RuleName",
    "RuleStep",
    "effective_tier",
    "get_supersession_min_confidence",
    "resolve",
    "tier_label",
    "tier_name",
]
