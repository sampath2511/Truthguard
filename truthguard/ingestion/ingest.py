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
from truthguard.ingestion.proposer import LLMInfo, propose_claims, retry_with_feedback
from truthguard.ingestion.supersession import run_supersession
from truthguard.ingestion.verifier import Rejection, VerifiedClaim, verify_claim
from truthguard.ledger.db import get_session
from truthguard.ledger.embeddings import embed
from truthguard.ledger.models import (
    Claim,
    Document,
    DocumentChunk,
    RejectedClaim,
    authority_tier_for_doc_type,
)
from truthguard.retrieval.query_analysis import normalize_unit, resolve_canonical_key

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
    llm_info: Optional[LLMInfo] = None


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
    chunk_embeddings = embed([c.text for c in chunks]) if chunks else []
    chunk_rows: list[DocumentChunk] = []
    for chunk, c_vec in zip(chunks, chunk_embeddings):
        c_row = DocumentChunk(
            doc_id=doc.doc_id,
            text=chunk.text,
            start_char=chunk.start_char,
            end_char=chunk.end_char,
            page=page_for_offset(parsed.page_map, chunk.start_char),
            section_title=chunk.section_title,
            embedding=c_vec,
        )
        session.add(c_row)
        chunk_rows.append(c_row)
    session.flush()

    seen_keys: set[tuple[str, str, str, str]] = set()
    verified_items: list[tuple[VerifiedClaim, DocumentChunk]] = []
    proposed_count = 0
    rejected_count = 0
    needs_review_count = 0
    last_llm_info: Optional[LLMInfo] = None
    total_attempts = 0
    any_fallback = False

    for chunk, chunk_row in zip(chunks, chunk_rows):
        chunk_llm_meta: dict[str, Any] = {}
        proposed = propose_claims(
            chunk.text,
            doc_meta=meta,
            client=llm_client,
            cache_dir=cache_dir,
            use_cache=use_cache,
            llm_metadata_out=chunk_llm_meta,
        )
        c_info: Optional[LLMInfo] = chunk_llm_meta.get("llm_info")
        if c_info is not None:
            total_attempts += c_info.attempts
            any_fallback = any_fallback or c_info.fallback_used
            last_llm_info = c_info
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
                verified_items.append((result, chunk_row))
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

    embeddings = (
        embed([vc.claim_text for vc, _ in verified_items]) if verified_items else []
    )
    existing_registry: dict[tuple[str, str], set[str]] = {}
    for row_sub, row_pred, row_unit in session.execute(
        select(Claim.subject, Claim.predicate, Claim.unit).distinct()
    ).all():
        key_pair = (str(row_sub), str(row_pred))
        u_bucket = existing_registry.setdefault(key_pair, set())
        nu = normalize_unit(row_unit)
        if nu:
            u_bucket.add(nu)

    default_tier = meta.get("authority_tier") or authority_tier_for_doc_type(doc.doc_type)
    default_status = str(meta.get("status") or "approved")

    for (vc, chunk_row), vec in zip(verified_items, embeddings):
        page_no = page_for_offset(parsed.page_map, vc.start_char)
        raw_attribute = vc.predicate
        canon_subject, canon_predicate, _ = resolve_canonical_key(
            vc.subject, raw_attribute, vc.unit, existing_registry
        )
        reg_bucket = existing_registry.setdefault((canon_subject, canon_predicate), set())
        nu_new = normalize_unit(vc.unit)
        if nu_new:
            reg_bucket.add(nu_new)

        scope_val = (
            vc.scope
            or (
                str(vc.qualifiers["applies_to"]).strip()
                if vc.qualifiers.get("applies_to")
                else None
            )
            or (str(meta["scope"]).strip() if meta.get("scope") else None)
        )
        eff_from = (
            vc.effective_from
            or _parse_optional_date(vc.qualifiers.get("effective_from"))
            or doc.effective_date
        )
        eff_to = vc.effective_to or _parse_optional_date(vc.qualifiers.get("effective_to"))
        session.add(
            Claim(
                doc_id=doc.doc_id,
                chunk_id=chunk_row.chunk_id,
                claim_text=vc.claim_text,
                subject=canon_subject,
                predicate=canon_predicate,
                raw_attribute=raw_attribute,
                value=vc.value,
                unit=vc.unit,
                scope=scope_val,
                effective_from=eff_from,
                effective_to=eff_to,
                authority_tier=int(default_tier),
                status=default_status,
                review_state="pending" if vc.needs_review else "auto_accepted",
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

    final_llm_info = (
        last_llm_info.model_copy(
            update={"attempts": total_attempts, "fallback_used": any_fallback}
        )
        if last_llm_info is not None
        else None
    )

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
        llm_info=final_llm_info,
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
