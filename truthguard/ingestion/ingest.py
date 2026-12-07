"""Offline ingestion pipeline and CLI for TruthGuard."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import date
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.orm import Session

from truthguard.ingestion.chunker import chunk_document
from truthguard.ingestion.parsers import page_for_offset, parse_document
from truthguard.ingestion.proposer import propose_claims, retry_with_feedback
from truthguard.ingestion.supersession import run_supersession
from truthguard.ingestion.verifier import Rejection, VerifiedClaim, verify_claim
from truthguard.ledger.db import get_session
from truthguard.ledger.embeddings import embed
from truthguard.ledger.models import Claim, Document, RejectedClaim

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}


class IngestReport(BaseModel):
    """Summary metrics for a single document ingestion run."""

    doc_id: Optional[str] = None
    title: str
    skipped: bool = False
    chunks: int = 0
    proposed: int = 0
    verified: int = 0
    rejected: int = 0
    needs_review: int = 0
    links_created: int = 0
    pass_rate: float = 0.0


def _parse_optional_date(val: Any) -> Optional[date]:
    """Convert an ISO date string or date object to `datetime.date`."""
    if val is None or val == "":
        return None
    if isinstance(val, date):
        return val
    return date.fromisoformat(str(val))


def _ingest_with_session(
    file_path: Path,
    meta: dict[str, Any],
    session: Session,
    llm_client: Any | None = None,
    use_cache: bool = True,
    cache_dir: str | Path | None = None,
    use_llm_confirm: bool = False,
    enable_retry_feedback: bool = False,
) -> IngestReport:
    """Execute the full ingestion pipeline within an active SQLAlchemy Session."""
    parsed = parse_document(file_path)
    title = str(meta.get("title") or file_path.stem)

    existing = session.scalar(
        select(Document).where(Document.content_hash == parsed.content_hash)
    )
    if existing is not None:
        logger.info("Skipping already-ingested document %r (hash=%s)", title, parsed.content_hash)
        return IngestReport(
            doc_id=str(existing.doc_id),
            title=existing.title,
            skipped=True,
        )

    doc = Document(
        title=title,
        issuer=meta.get("issuer"),
        doc_type=meta.get("doc_type"),
        issue_date=_parse_optional_date(meta.get("issue_date")),
        effective_date=_parse_optional_date(meta.get("effective_date")),
        version=meta.get("version"),
        content_hash=parsed.content_hash,
        full_text=parsed.text,
    )
    session.add(doc)
    session.flush()

    chunks = chunk_document(parsed.text)
    seen_keys: set[tuple[str, str, str, str]] = set()
    verified_items: list[VerifiedClaim] = []
    proposed_count = 0
    rejected_count = 0
    needs_review_count = 0

    for chunk in chunks:
        proposed = propose_claims(
            chunk.text,
            doc_meta=meta,
            client=llm_client,
            cache_dir=cache_dir,
            use_cache=use_cache,
        )
        proposed_count += len(proposed)

        for claim in proposed:
            result = verify_claim(claim, chunk, doc_id=doc.doc_id, seen_keys=seen_keys)
            if isinstance(result, Rejection) and enable_retry_feedback and result.reason == "QUOTE_NOT_FOUND":
                corrected = retry_with_feedback(
                    chunk.text, claim, result.reason, doc_meta=meta, client=llm_client
                )
                if corrected is not None:
                    result = verify_claim(
                        corrected, chunk, doc_id=doc.doc_id, seen_keys=seen_keys
                    )

            if isinstance(result, VerifiedClaim):
                verified_items.append(result)
                if result.needs_review:
                    needs_review_count += 1
            else:
                rejected_count += 1
                session.add(
                    RejectedClaim(
                        doc_id=doc.doc_id,
                        raw_json=result.raw_claim,
                        reason=result.reason,
                    )
                )

    embeddings = embed([vc.claim_text for vc in verified_items]) if verified_items else []

    for vc, vec in zip(verified_items, embeddings):
        page_no = page_for_offset(parsed.page_map, vc.start_char)
        session.add(
            Claim(
                doc_id=doc.doc_id,
                claim_text=vc.claim_text,
                subject=vc.subject,
                predicate=vc.predicate,
                value=vc.value,
                qualifiers=vc.qualifiers,
                quote=vc.quote,
                start_char=vc.start_char,
                end_char=vc.end_char,
                page=page_no,
                section_title=vc.section_title,
                verified=vc.verified,
                needs_review=vc.needs_review,
                embedding=vec,
            )
        )

    session.flush()
    links_created = run_supersession(
        session, use_llm_confirm=use_llm_confirm, llm_client=llm_client
    )
    session.commit()

    verified_count = len(verified_items)
    pass_rate = round(verified_count / proposed_count, 4) if proposed_count > 0 else 0.0

    report = IngestReport(
        doc_id=str(doc.doc_id),
        title=doc.title,
        skipped=False,
        chunks=len(chunks),
        proposed=proposed_count,
        verified=verified_count,
        rejected=rejected_count,
        needs_review=needs_review_count,
        links_created=links_created,
        pass_rate=pass_rate,
    )
    logger.info("Ingested %r: %s", doc.title, report.model_dump())
    return report


def ingest_file(
    path: str | Path,
    meta: dict[str, Any] | None = None,
    session: Session | None = None,
    llm_client: Any | None = None,
    use_cache: bool = True,
    cache_dir: str | Path | None = None,
    use_llm_confirm: bool = False,
    enable_retry_feedback: bool = False,
) -> IngestReport:
    """Ingest a single document file into the TruthGuard Postgres Truth Ledger."""
    file_path = Path(path)
    resolved_meta = dict(meta or {})

    if session is not None:
        return _ingest_with_session(
            file_path=file_path,
            meta=resolved_meta,
            session=session,
            llm_client=llm_client,
            use_cache=use_cache,
            cache_dir=cache_dir,
            use_llm_confirm=use_llm_confirm,
            enable_retry_feedback=enable_retry_feedback,
        )

    with get_session() as owned_session:
        return _ingest_with_session(
            file_path=file_path,
            meta=resolved_meta,
            session=owned_session,
            llm_client=llm_client,
            use_cache=use_cache,
            cache_dir=cache_dir,
            use_llm_confirm=use_llm_confirm,
            enable_retry_feedback=enable_retry_feedback,
        )


def _load_sidecar_meta(file_path: Path, defaults: dict[str, Any]) -> dict[str, Any]:
    """Merge optional `<file>.meta.json` sidecar metadata over CLI defaults."""
    meta = {k: v for k, v in defaults.items() if v is not None}
    sidecar = Path(f"{file_path}.meta.json")
    if sidecar.exists():
        sidecar_data = json.loads(sidecar.read_text(encoding="utf-8"))
        meta.update(sidecar_data)
    if "title" not in meta or not meta["title"]:
        meta["title"] = file_path.stem
    return meta


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for ingesting a file or folder of documents."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )
    parser = argparse.ArgumentParser(description="Ingest documents into TruthGuard.")
    parser.add_argument("target", help="Path to a document file or folder of documents.")
    parser.add_argument("--title", default=None, help="Document title.")
    parser.add_argument("--issuer", default=None, help="Issuing authority.")
    parser.add_argument("--doc-type", dest="doc_type", default=None, help="Document type.")
    parser.add_argument("--issue-date", dest="issue_date", default=None, help="YYYY-MM-DD")
    parser.add_argument(
        "--effective-date", dest="effective_date", default=None, help="YYYY-MM-DD"
    )
    parser.add_argument("--version", default=None, help="Document version.")
    args = parser.parse_args(argv)

    target = Path(args.target)
    defaults = {
        "title": args.title,
        "issuer": args.issuer,
        "doc_type": args.doc_type,
        "issue_date": args.issue_date,
        "effective_date": args.effective_date,
        "version": args.version,
    }

    reports: list[dict[str, Any]] = []
    if target.is_dir():
        files = sorted(
            p
            for p in target.iterdir()
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
        )
        for fpath in files:
            meta = _load_sidecar_meta(fpath, defaults)
            reports.append(ingest_file(fpath, meta=meta).model_dump())
    elif target.is_file():
        meta = _load_sidecar_meta(target, defaults)
        reports.append(ingest_file(target, meta=meta).model_dump())
    else:
        logger.error("Target path not found: %s", target)
        return 1

    sys.stdout.write(json.dumps(reports, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
