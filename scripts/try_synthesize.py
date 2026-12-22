"""Live smoke test for TruthGuard Step 3 Synthesizer against Postgres."""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Optional

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from truthguard.ingestion.proposer import _load_env  # noqa: E402
from truthguard.ledger.db import get_session  # noqa: E402
from truthguard.retrieval.retriever import retrieve  # noqa: E402
from truthguard.synthesis.synthesizer import synthesize  # noqa: E402

logger = logging.getLogger(__name__)

SMOKE_QUESTIONS: list[tuple[str, Optional[str]]] = [
    ("How many days of annual leave does a full-time employee get?", None),
    ("How many days of annual leave does a full-time employee get?", "2024-04-15"),
    ("How long is maternity leave?", None),
    ("How many days per week can I work from home?", None),
    ("What is the daily meal allowance for domestic travel?", None),
    ("What is the company dress code?", None),
]


def _has_real_api_key() -> tuple[bool, str]:
    """Check whether a real API key is configured for the active LLM_PROVIDER."""
    _load_env()
    provider = os.getenv("LLM_PROVIDER", "anthropic").strip().lower()
    if provider == "gemini":
        key = (os.getenv("GEMINI_API_KEY") or "").strip()
        return bool(key and key != "your-gemini-api-key-here"), provider
    if provider == "anthropic":
        key = (os.getenv("ANTHROPIC_API_KEY") or "").strip()
        return bool(key and key != "sk-ant-your-key-here"), provider
    return False, provider


def _is_rate_limit(exc: Exception) -> bool:
    """Detect transient rate-limit / 503 availability errors for backoff retry."""
    msg = str(exc).lower()
    name = type(exc).__name__.lower()
    return (
        "429" in msg
        or "503" in msg
        or "unavailable" in msg
        or "resource_exhausted" in msg
        or "rate" in msg
        or "ratelimit" in name
    )


def main() -> int:
    """Run live synthesis across 6 smoke questions if a provider key is set."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )
    has_key, provider = _has_real_api_key()
    if not has_key:
        msg = f"No real API key configured for LLM_PROVIDER={provider!r}; skipping live smoke run."
        logger.info(msg)
        sys.stdout.write(json.dumps({"skipped": True, "reason": msg}, indent=2) + "\n")
        return 0

    results: list[dict[str, object]] = []
    with get_session() as session:
        for question, as_of in SMOKE_QUESTIONS:
            ret = retrieve(question=question, as_of=as_of, session=session)
            draft = None
            last_err: Optional[Exception] = None
            for attempt in range(1, 4):
                try:
                    draft = synthesize(ret)
                    break
                except Exception as exc:
                    last_err = exc
                    if _is_rate_limit(exc) and attempt < 3:
                        wait_s = 2 ** attempt
                        logger.warning(
                            "Rate limited on attempt %d (%s); backing off %ds.",
                            attempt,
                            exc,
                            wait_s,
                        )
                        time.sleep(wait_s)
                    else:
                        raise

            if draft is None and last_err is not None:
                raise last_err

            assert draft is not None
            compact = {
                "question": question,
                "as_of": draft.as_of.isoformat(),
                "status": draft.status,
                "abstain_reason": draft.abstain_reason,
                "dropped_count": len(draft.dropped),
                "claims": [
                    {
                        "id": c.answer_claim_id,
                        "kind": c.kind,
                        "value": f"{c.value} {c.unit}".strip() if c.unit else c.value,
                        "statement": c.statement,
                        "sources": [
                            f"{draft.evidence[sid].doc_title} (p{draft.evidence[sid].page})"
                            for sid in c.source_ids
                            if sid in draft.evidence
                        ],
                    }
                    for c in draft.claims
                ],
            }
            results.append(compact)

    sys.stdout.write(json.dumps(results, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
