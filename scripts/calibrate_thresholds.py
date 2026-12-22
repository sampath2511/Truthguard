"""Measure real similarity & fuzzy scores on current Postgres DB to calibrate thresholds."""

from __future__ import annotations

import json
import logging
import re
import sys
from pathlib import Path

from rapidfuzz import fuzz
from sqlalchemy import select

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from truthguard.ledger.db import get_session  # noqa: E402
from truthguard.ledger.embeddings import embed  # noqa: E402
from truthguard.ledger.models import Claim, DocumentChunk  # noqa: E402
from truthguard.retrieval.query_analysis import (  # noqa: E402
    extract_content_tokens,
    get_key_min_similarity,
    normalize_question,
)
from truthguard.retrieval.retriever import retrieve  # noqa: E402
from truthguard.retrieval.search import get_vector_min_similarity  # noqa: E402

logger = logging.getLogger(__name__)

SHOULD_MATCH = [
    "annual leave days",
    "maternity leave",
    "WFH days per week",
    "core hours",
    "meal allowance",
    "minimum password length",
    "receipts above Rs 500",
    "How much time off do staff get each year?",
]

SHOULD_NOT_MATCH = [
    "What is the company dress code?",
    "who is the CEO",
    "cafeteria timings",
    "office address",
    "stock options",
    "parental leave for fathers",
]


def _dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _content_tokens(text: str) -> set[str]:
    return set(extract_content_tokens(text))


def main() -> int:
    """Print top claim, chunk, and ledger-key similarity metrics and retriever results."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    vec_floor = get_vector_min_similarity()
    key_floor = get_key_min_similarity()

    with get_session() as session:
        claims = list(
            session.scalars(select(Claim).where(Claim.status == "approved")).all()
        )
        chunks = list(session.scalars(select(DocumentChunk)).all())
        key_rows = list(session.execute(select(Claim.subject, Claim.predicate).distinct()).all())

        keys = [(str(r[0]), str(r[1])) for r in key_rows]
        key_texts = [f"{s} {a.replace('_', ' ')}" for s, a in keys]
        key_vecs = embed(key_texts) if key_texts else []

        def analyze(label: str, queries: list[str]) -> list[dict[str, object]]:
            rows: list[dict[str, object]] = []
            for q in queries:
                norm_q = normalize_question(q)
                q_vec = embed([norm_q])[0]
                q_toks = _content_tokens(norm_q)

                best_claim_cos = -1.0
                best_claim_text = ""
                for c in claims:
                    if c.embedding is not None:
                        sim = _dot(q_vec, list(c.embedding))
                        if sim > best_claim_cos:
                            best_claim_cos = sim
                            best_claim_text = c.claim_text[:60]

                best_chunk_cos = -1.0
                for ch in chunks:
                    if ch.embedding is not None:
                        sim = _dot(q_vec, list(ch.embedding))
                        if sim > best_chunk_cos:
                            best_chunk_cos = sim

                best_key_cos = -1.0
                best_key_name = ""
                best_key_tok_overlap = 0
                best_key_fuzzy = 0.0
                best_key_combined = -1.0
                q_clean = " ".join(sorted(q_toks)) if q_toks else norm_q.lower()
                for (s, a), k_text, k_vec in zip(keys, key_texts, key_vecs):
                    cos = _dot(q_vec, k_vec)
                    k_toks = _content_tokens(k_text)
                    k_clean = " ".join(sorted(k_toks)) if k_toks else k_text.lower()
                    overlap = len(q_toks & k_toks)
                    fuz = fuzz.token_set_ratio(q_clean, k_clean) / 100.0
                    comb = 0.68 * cos + 0.32 * fuz
                    if cos > best_key_cos:
                        best_key_cos = cos
                        best_key_name = f"({s}, {a})"
                        best_key_tok_overlap = overlap
                        best_key_fuzzy = fuz
                        best_key_combined = comb

                res = retrieve(question=q, session=session, top_k=5)
                rows.append(
                    {
                        "group": label,
                        "query": q,
                        "normalized_query": norm_q,
                        "q_tokens": sorted(q_toks),
                        "best_claim_cos": round(best_claim_cos, 4),
                        "best_claim_sample": best_claim_text,
                        "best_chunk_cos": round(best_chunk_cos, 4),
                        "best_key_cos": round(best_key_cos, 4),
                        "best_key_combined": round(best_key_combined, 4),
                        "best_key_fuzzy": round(best_key_fuzzy, 4),
                        "best_key_tok_overlap": best_key_tok_overlap,
                        "best_key": best_key_name,
                        "retrieved_claims_count": len(res.claims),
                        "no_relevant_evidence": res.no_relevant_evidence,
                        "top_claim_value": res.claims[0].value if res.claims else None,
                    }
                )
            return rows

        report = {
            "thresholds": {
                "VECTOR_MIN_SIMILARITY": vec_floor,
                "KEY_MIN_SIMILARITY": key_floor,
            },
            "should_match": analyze("SHOULD_MATCH", SHOULD_MATCH),
            "should_not_match": analyze("SHOULD_NOT_MATCH", SHOULD_NOT_MATCH),
        }
    sys.stdout.write(json.dumps(report, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
