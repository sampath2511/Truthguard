"""Standalone live verification of OpenRouter backup models using an isolated temporary ledger.

Never modifies or reads the user's live Truth Ledger database.
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
import uuid
from datetime import date
from pathlib import Path
from typing import Any

from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from truthguard.critic.config import CriticSettings  # noqa: E402
from truthguard.critic.critic import critique  # noqa: E402
from truthguard.ledger.db import get_database_url  # noqa: E402
from truthguard.ledger.embeddings import embed  # noqa: E402
from truthguard.ledger.models import Base, Claim, Document, DocumentChunk  # noqa: E402
from truthguard.llm_provider import (  # noqa: E402
    CIRCUIT_REGISTRY,
    OpenRouterClientAdapter,
    _load_env,
    get_llm_settings,
    is_real_api_key,
    verify_openrouter_models,
)
from truthguard.retrieval.retriever import retrieve  # noqa: E402
from truthguard.synthesis.synthesizer import synthesize  # noqa: E402

logger = logging.getLogger(__name__)


def _create_isolated_session() -> tuple[Session, str, Any, str]:
    base_url = make_url(get_database_url())
    tmp_db = f"truthguard_tryfallback_{uuid.uuid4().hex[:8]}"
    admin_engine = create_engine(base_url.set(database="postgres"), isolation_level="AUTOCOMMIT")
    with admin_engine.connect() as conn:
        conn.execute(text(f'CREATE DATABASE "{tmp_db}"'))
    admin_engine.dispose()

    tmp_url = base_url.set(database=tmp_db).render_as_string(hide_password=False)
    engine = create_engine(tmp_url, pool_pre_ping=True)
    with engine.begin() as conn:
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
    Base.metadata.create_all(engine)
    session = Session(engine)
    return session, tmp_db, engine, base_url.render_as_string(hide_password=False)


def _drop_isolated_session(session: Session, tmp_db: str, engine: Any, base_url_str: str) -> None:
    session.close()
    engine.dispose()
    base_url = make_url(base_url_str)
    admin_engine = create_engine(base_url.set(database="postgres"), isolation_level="AUTOCOMMIT")
    with admin_engine.connect() as conn:
        conn.execute(
            text(
                "SELECT pg_terminate_backend(pid) FROM pg_stat_activity "
                "WHERE datname = :db AND pid <> pg_backend_pid()"
            ),
            {"db": tmp_db},
        )
        conn.execute(text(f'DROP DATABASE IF EXISTS "{tmp_db}"'))
    admin_engine.dispose()


def _seed_sample_leave_policy(session: Session) -> None:
    doc_text = (
        "Employee Leave Policy 2026\n"
        "Effective from 2026-01-01.\n"
        "Full-time employees receive 20 days of annual leave per calendar year."
    )
    doc = Document(
        title="Employee Leave Policy 2026",
        issuer="People Operations",
        doc_type="policy",
        issue_date=date(2025, 12, 15),
        effective_date=date(2026, 1, 1),
        content_hash=f"tryfallback_{uuid.uuid4().hex[:8]}",
        full_text=doc_text,
    )
    session.add(doc)
    session.flush()

    chunk = DocumentChunk(
        doc_id=doc.doc_id,
        text=doc_text,
        start_char=0,
        end_char=len(doc_text),
        page=1,
        section_title="Annual Leave",
        embedding=embed([doc_text])[0],
    )
    session.add(chunk)
    session.flush()

    quote = "Full-time employees receive 20 days of annual leave per calendar year."
    start = doc_text.index(quote)
    claim = Claim(
        doc_id=doc.doc_id,
        chunk_id=chunk.chunk_id,
        claim_text=quote,
        subject="full-time employee",
        predicate="annual_leave_days",
        value="20",
        unit="days",
        scope="full-time",
        effective_from=date(2026, 1, 1),
        authority_tier=2,
        status="approved",
        review_state="auto_accepted",
        quote=quote,
        start_char=start,
        end_char=start + len(quote),
        page=1,
        embedding=embed([quote])[0],
    )
    session.add(claim)
    session.commit()


def main() -> int:
    _load_env()
    api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if not is_real_api_key(api_key):
        sys.stdout.write(
            json.dumps(
                {
                    "live_openrouter_ran": False,
                    "reason": "OPENROUTER_API_KEY is missing or placeholder; skipped real API test.",
                },
                indent=2,
            )
            + "\n"
        )
        return 0

    cfg = get_llm_settings()
    if not cfg.allow_free_fallback:
        sys.stdout.write(
            json.dumps(
                {
                    "live_openrouter_ran": False,
                    "reason": "LLM_ALLOW_FREE_FALLBACK=false; free OpenRouter fallback is disabled.",
                },
                indent=2,
            )
            + "\n"
        )
        return 0

    orig_chain = os.environ.get("LLM_PROVIDER_CHAIN")
    orig_models = os.environ.get("OPENROUTER_MODELS")
    # Verify the two default prompt candidates + any available free Nemotron replacements
    probe_models = (
        orig_models
        or "nvidia/nemotron-3-ultra-550b-a55b:free,nvidia/nemotron-nano-9b-v2:free"
    )
    os.environ["OPENROUTER_MODELS"] = probe_models
    cfg = get_llm_settings()
    catalog_report = verify_openrouter_models(cfg)
    verified_slugs = [
        row["slug"]
        for row in catalog_report.get("configured_checks", [])
        if row.get("available") and row.get("is_free")
    ]
    for cand in catalog_report.get("available_free_nemotron", []):
        if cand["slug"] not in verified_slugs:
            verified_slugs.append(cand["slug"])

    # Refresh catalog verification map covering every verified free Nemotron candidate before looping
    if verified_slugs:
        os.environ["OPENROUTER_MODELS"] = ",".join(verified_slugs)
        verify_openrouter_models(get_llm_settings())

    question = "How many days of annual leave does a full-time employee get?"
    results: list[dict[str, Any]] = []

    session, tmp_db, engine, base_url_str = _create_isolated_session()
    try:
        _seed_sample_leave_policy(session)
        ret = retrieve(
            question=question,
            as_of="2026-06-01",
            asker_scope="full-time",
            top_k=5,
            session=session,
        )

        critic_settings = CriticSettings(
            llm_mode="off",
            max_llm_calls_per_run=0,
            counter_query_max=8,
            nli_model=os.getenv("NLI_MODEL", "cross-encoder/nli-deberta-v3-small"),
            nli_entail_min=float(os.getenv("NLI_ENTAIL_MIN", "0.65")),
            nli_contra_min=float(os.getenv("NLI_CONTRA_MIN", "0.50")),
            nli_cache_dir=".cache/critic_nli_tryfallback",
        )

        # Force each verified OpenRouter model independently (bypassing Gemini completely).
        try:
            for slug in verified_slugs:
                CIRCUIT_REGISTRY.clear()
                os.environ["LLM_PROVIDER_CHAIN"] = "openrouter"
                os.environ["OPENROUTER_MODELS"] = slug
                t0 = time.perf_counter()
                entry: dict[str, Any] = {"provider": "openrouter", "model": slug}
                try:
                    draft = synthesize(
                        retrieval_result=ret,
                        round=1,
                        use_cache=False,
                        session=session,
                    )
                    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                    rep = critique(
                        draft=draft,
                        retrieval_result=ret,
                        db_session=session,
                        round=1,
                        settings=critic_settings,
                    )
                    citation_chk = next((c for c in rep.checks if c.check == "CITATION"), None)
                    entry.update(
                        {
                            "ok": True,
                            "latency_ms": latency_ms,
                            "draft_status": draft.status,
                            "claims_count": len(draft.claims),
                            "claims": [c.model_dump(mode="json") for c in draft.claims],
                            "dropped_count": len(draft.dropped),
                            "pydantic_validation": "passed",
                            "citation_validation": citation_chk.status if citation_chk else "unknown",
                            "critic_passed": rep.passed,
                            "per_claim_status": rep.per_claim_status,
                            "findings": [f.model_dump(mode="json") for f in rep.findings],
                        }
                    )
                except Exception as exc:
                    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                    entry.update(
                        {
                            "ok": False,
                            "latency_ms": latency_ms,
                            "error": str(exc)[:300],
                        }
                    )
                results.append(entry)
        finally:
            if orig_chain is None:
                os.environ.pop("LLM_PROVIDER_CHAIN", None)
            else:
                os.environ["LLM_PROVIDER_CHAIN"] = orig_chain
            if orig_models is None:
                os.environ.pop("OPENROUTER_MODELS", None)
            else:
                os.environ["OPENROUTER_MODELS"] = orig_models
    finally:
        _drop_isolated_session(session, tmp_db, engine, base_url_str)

    report = {
        "live_openrouter_ran": True,
        "question": question,
        "catalog_verification": catalog_report,
        "model_runs": results,
    }
    sys.stdout.write(json.dumps(report, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
