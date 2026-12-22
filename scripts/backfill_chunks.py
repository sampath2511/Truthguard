"""Idempotent backfill script to populate `chunks` and link existing `claims.chunk_id`."""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Optional

from sqlalchemy import func, select
from sqlalchemy.orm import Session

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from truthguard.ingestion.chunker import chunk_document  # noqa: E402
from truthguard.ledger.db import get_session  # noqa: E402
from truthguard.ledger.embeddings import embed  # noqa: E402
from truthguard.ledger.models import Claim, Document, DocumentChunk  # noqa: E402

logger = logging.getLogger(__name__)


def _best_matching_chunk(
    claim: Claim, doc_chunks: list[DocumentChunk]
) -> Optional[DocumentChunk]:
    """Return the chunk containing the claim span, or the chunk with maximum overlap."""
    if not doc_chunks:
        return None
    for ch in doc_chunks:
        if ch.start_char <= claim.start_char and claim.end_char <= ch.end_char:
            return ch

    best_chunk: Optional[DocumentChunk] = None
    best_overlap = -1
    for ch in doc_chunks:
        overlap = max(0, min(claim.end_char, ch.end_char) - max(claim.start_char, ch.start_char))
        if overlap > best_overlap:
            best_overlap = overlap
            best_chunk = ch
    return best_chunk


def backfill_chunks(session: Session) -> dict[str, int]:
    """Rebuild missing chunks with embeddings and link unlinked claims by span containment."""
    docs = list(session.scalars(select(Document)).all())
    chunks_created = 0
    claims_linked = 0

    for doc in docs:
        existing_chunks = list(
            session.scalars(
                select(DocumentChunk)
                .where(DocumentChunk.doc_id == doc.doc_id)
                .order_by(DocumentChunk.start_char.asc())
            ).all()
        )

        if not existing_chunks:
            raw_chunks = chunk_document(doc.full_text)
            embeddings = embed([c.text for c in raw_chunks]) if raw_chunks else []
            doc_claims = list(
                session.scalars(select(Claim).where(Claim.doc_id == doc.doc_id)).all()
            )
            for c, vec in zip(raw_chunks, embeddings):
                # Infer page from any existing claim inside this chunk span, else 1
                inferred_page = 1
                for cl in doc_claims:
                    if c.start_char <= cl.start_char and cl.end_char <= c.end_char:
                        inferred_page = cl.page
                        break
                row = DocumentChunk(
                    doc_id=doc.doc_id,
                    text=c.text,
                    start_char=c.start_char,
                    end_char=c.end_char,
                    page=inferred_page,
                    section_title=c.section_title,
                    embedding=vec,
                )
                session.add(row)
                existing_chunks.append(row)
                chunks_created += 1
            session.flush()

        unlinked_claims = list(
            session.scalars(
                select(Claim).where(
                    Claim.doc_id == doc.doc_id, Claim.chunk_id.is_(None)
                )
            ).all()
        )
        for cl in unlinked_claims:
            match = _best_matching_chunk(cl, existing_chunks)
            if match is not None:
                cl.chunk_id = match.chunk_id
                claims_linked += 1

    session.commit()

    total_docs = int(session.scalar(select(func.count(Document.doc_id))) or 0)
    total_chunks = int(session.scalar(select(func.count(DocumentChunk.chunk_id))) or 0)
    total_claims = int(session.scalar(select(func.count(Claim.claim_id))) or 0)

    summary = {
        "documents": total_docs,
        "chunks": total_chunks,
        "claims": total_claims,
        "chunks_created": chunks_created,
        "claims_linked": claims_linked,
    }
    logger.info("Chunk backfill complete: %s", summary)
    return summary


def main() -> int:
    """CLI entrypoint for idempotent chunk backfill."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )
    with get_session() as session:
        summary = backfill_chunks(session)
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
