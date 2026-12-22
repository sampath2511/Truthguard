"""TruthGuard Step 4 Red-Team Critic module."""

from truthguard.critic.config import (
    BASELINE_COUNTER_TERMS,
    CriticSettings,
    get_critic_settings,
)
from truthguard.critic.critic import critique
from truthguard.critic.loop import run_checked_answer
from truthguard.critic.schemas import (
    BorderlinePairRecord,
    CheckedAnswer,
    CheckSummary,
    ConflictClaimSummary,
    CriticReport,
    CriticRoundRecord,
    CriticStats,
    Finding,
    RemovedClaimRecord,
)

__all__ = [
    "BASELINE_COUNTER_TERMS",
    "BorderlinePairRecord",
    "CheckSummary",
    "CheckedAnswer",
    "ConflictClaimSummary",
    "CriticReport",
    "CriticRoundRecord",
    "CriticSettings",
    "CriticStats",
    "Finding",
    "RemovedClaimRecord",
    "critique",
    "get_critic_settings",
    "run_checked_answer",
]
