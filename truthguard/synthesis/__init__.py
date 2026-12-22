"""TruthGuard Step 3 Synthesizer module: grounded atomic answer drafting."""

from truthguard.synthesis.schemas import (
    AnswerClaim,
    CriticFinding,
    DraftAnswer,
    DroppedClaimLog,
    EvidenceRecord,
)
from truthguard.synthesis.synthesizer import (
    MAX_ROUNDS,
    RevisionLimitReached,
    synthesize,
)

__all__ = [
    "AnswerClaim",
    "CriticFinding",
    "DraftAnswer",
    "DroppedClaimLog",
    "EvidenceRecord",
    "MAX_ROUNDS",
    "RevisionLimitReached",
    "synthesize",
]
