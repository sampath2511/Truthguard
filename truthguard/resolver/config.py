"""Configuration constants and helpers for the Step 5 Resolver Authority Calculus."""

from __future__ import annotations

import logging
import os
from typing import Optional

from truthguard.ingestion.proposer import _load_env

logger = logging.getLogger(__name__)

# Authoritative strict rule evaluation order in Step 5 Authority Calculus
RULE_ORDER: tuple[str, ...] = (
    "STATUS",
    "DATE",
    "SCOPE",
    "SUPERSESSION",
    "AUTHORITY",
    "RECENCY",
)

# Tier mapping: lower number = higher legal/organizational authority
AUTHORITY_TIER_NAMES: dict[int, str] = {
    1: "statute",
    2: "policy/amendment",
    3: "manual",
    4: "FAQ",
    5: "email",
}

DEFAULT_AUTHORITY_TIER: int = 3
DEFAULT_SUPERSESSION_MIN_CONFIDENCE: float = 0.8


def effective_tier(tier: Optional[int]) -> int:
    """Return numeric tier, treating None as tier 3 (manual)."""
    return int(tier) if tier is not None else DEFAULT_AUTHORITY_TIER


def tier_name(tier: Optional[int]) -> str:
    """Return the configured human-readable name for a tier (null treated as tier 3)."""
    t = effective_tier(tier)
    return AUTHORITY_TIER_NAMES.get(t, f"tier {t}")


def tier_label(tier: Optional[int]) -> str:
    """Return formatted 'Name (tier N)' string for deterministic explanations."""
    t = effective_tier(tier)
    name = tier_name(t)
    if t in AUTHORITY_TIER_NAMES:
        return f"{name} (tier {t})"
    return name


def get_supersession_min_confidence() -> float:
    """Return SUPERSESSION_MIN_CONFIDENCE threshold from env (default 0.8)."""
    _load_env()
    raw = os.getenv("SUPERSESSION_MIN_CONFIDENCE", "").strip()
    if not raw:
        return DEFAULT_SUPERSESSION_MIN_CONFIDENCE
    try:
        val = float(raw)
        return max(0.0, min(1.0, val))
    except ValueError:
        logger.warning(
            "Invalid SUPERSESSION_MIN_CONFIDENCE=%r; using default %.2f",
            raw,
            DEFAULT_SUPERSESSION_MIN_CONFIDENCE,
        )
        return DEFAULT_SUPERSESSION_MIN_CONFIDENCE
