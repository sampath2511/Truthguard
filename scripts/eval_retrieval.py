"""Evaluate TruthGuard retrieval quality (Recall@5 and MRR) across 10 hand-written queries."""

from __future__ import annotations

import json
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from truthguard.ledger.db import get_session  # noqa: E402
from truthguard.retrieval.retriever import retrieve  # noqa: E402

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class EvalCase:
    """Single retrieval benchmark case."""

    question: str
    as_of: Optional[str]
    asker_scope: Optional[str]
    expected_value: str
    expected_doc_substr: str = ""


EVAL_CASES: list[EvalCase] = [
    EvalCase(
        question="What is the attendance requirement for undergraduate students?",
        as_of="2025-01-01",
        asker_scope=None,
        expected_value="70%",
        expected_doc_substr="2024",
    ),
    EvalCase(
        question="What was the attendance requirement in 2023?",
        as_of="2023-01-01",
        asker_scope=None,
        expected_value="75%",
        expected_doc_substr="2022",
    ),
    EvalCase(
        question="minimum presence for undergraduates",
        as_of="2025-01-01",
        asker_scope=None,
        expected_value="70%",
    ),
    EvalCase(
        question="What is the contractor attendance requirement?",
        as_of="2025-01-01",
        asker_scope="contractor",
        expected_value="90%",
        expected_doc_substr="FAQ",
    ),
    EvalCase(
        question="What does the student FAQ say about UG attendance?",
        as_of="2025-01-01",
        asker_scope="UG",
        expected_value="65%",
        expected_doc_substr="FAQ",
    ),
    EvalCase(
        question="What did the Dean Office email say about attendance?",
        as_of="2025-01-01",
        asker_scope="UG",
        expected_value="80%",
        expected_doc_substr="Email",
    ),
    EvalCase(
        question="What is the revised semester examination fee?",
        as_of="2024-04-01",
        asker_scope=None,
        expected_value="Rs 1500",
        expected_doc_substr="Revision",
    ),
    EvalCase(
        question="What was the exam fee before the March 20 revision?",
        as_of="2024-03-15",
        asker_scope=None,
        expected_value="Rs 1200",
        expected_doc_substr="Notice",
    ),
    EvalCase(
        question="Rs 1200",
        as_of="2024-06-01",
        asker_scope=None,
        expected_value="Rs 1200",
    ),
    EvalCase(
        question="When is the last date for examination fee payment without late fine?",
        as_of="2024-04-01",
        asker_scope=None,
        expected_value="2024-04-15",
    ),
]


def evaluate() -> dict[str, object]:
    """Run all EVAL_CASES against Postgres and compute Recall@5 and MRR."""
    hits_at_5 = 0
    rr_sum = 0.0
    details: list[dict[str, object]] = []

    with get_session() as session:
        for case in EVAL_CASES:
            res = retrieve(
                question=case.question,
                as_of=case.as_of,
                asker_scope=case.asker_scope,
                top_k=10,
                session=session,
            )
            rank: Optional[int] = None
            for idx, claim in enumerate(res.claims, start=1):
                val_ok = case.expected_value.lower() in claim.value.lower()
                doc_ok = (
                    not case.expected_doc_substr
                    or case.expected_doc_substr.lower() in claim.doc_title.lower()
                )
                if val_ok and doc_ok:
                    rank = idx
                    break

            if rank is not None and rank <= 5:
                hits_at_5 += 1
            if rank is not None:
                rr_sum += 1.0 / rank

            details.append(
                {
                    "question": case.question,
                    "expected_value": case.expected_value,
                    "rank": rank,
                    "top_claim_value": res.claims[0].value if res.claims else None,
                }
            )

    n = len(EVAL_CASES)
    recall_at_5 = round(hits_at_5 / n, 4)
    mrr = round(rr_sum / n, 4)
    summary = {
        "total_queries": n,
        "recall_at_5": recall_at_5,
        "mrr": mrr,
        "details": details,
    }
    logger.info("Retrieval eval: recall@5=%s, mrr=%s", recall_at_5, mrr)
    return summary


def main() -> int:
    """CLI entrypoint for retrieval evaluation."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )
    summary = evaluate()
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")
    return 0 if float(summary["recall_at_5"]) >= 0.9 else 1


if __name__ == "__main__":
    raise SystemExit(main())
