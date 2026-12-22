"""Offline unit and integration tests for TruthGuard multi-provider LLM fallback, retries, and circuit breakers."""

from __future__ import annotations

import json
import logging
import uuid
from datetime import date, datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session

from truthguard.alembic.versions import __file__ as _ALEMBIC_VERSIONS_MARKER  # noqa: F401
from truthguard.api.main import app, get_critic_client, get_synth_client
from truthguard.critic.config import CriticSettings
from truthguard.critic.critic import critique
from truthguard.critic.loop import run_checked_answer
from truthguard.ingestion.proposer import (
    Claim as ProposedClaim,
    _cache_key as proposer_cache_key,
    propose_claims,
)
from truthguard.ledger.db import get_db
from truthguard.ledger.embeddings import embed
from truthguard.ledger.models import Base, Claim, Document, DocumentChunk
from truthguard.llm_provider import (
    CIRCUIT_REGISTRY,
    MultiProviderClients,
    OpenRouterClientAdapter,
    ProviderUnavailable,
    USER_FRIENDLY_BUSY_MESSAGE,
    build_model_candidates,
    execute_llm_with_fallback,
    extract_json_text,
    get_llm_settings,
    get_llm_status,
    reset_llm_verification_caches,
    reset_openrouter_catalog_cache,
    resolve_provider_chain,
    verify_gemini_models,
    verify_openrouter_models,
)
from truthguard.retrieval.query_analysis import LedgerKey, QueryPlan
from truthguard.retrieval.retriever import RetrievalResult, RetrievedClaim
from truthguard.synthesis.schemas import AnswerClaim, DraftAnswer, EvidenceRecord
from truthguard.synthesis.synthesizer import _cache_key as synth_cache_key, synthesize


class _FakeHttpError(Exception):
    def __init__(self, status_code: int, message: str = "error", headers: dict[str, str] | None = None) -> None:
        super().__init__(f"{status_code} {message}")
        self.status_code = status_code
        self.headers = headers or {}


@pytest.fixture(autouse=True)
def _clean_llm_state(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep tests completely offline, deterministic, and isolated from host .env secrets."""
    CIRCUIT_REGISTRY.clear()
    reset_openrouter_catalog_cache()
    monkeypatch.setenv("TRUTHGUARD_SKIP_DOTENV", "1")
    for var in (
        "LLM_PROVIDER",
        "LLM_PROVIDER_CHAIN",
        "GEMINI_API_KEY",
        "GEMINI_MODEL",
        "GEMINI_FALLBACK_MODEL",
        "OPENROUTER_API_KEY",
        "OPENROUTER_MODELS",
        "OPENROUTER_BASE_URL",
        "ANTHROPIC_API_KEY",
        "LLM_MODEL",
        "LLM_ALLOW_FREE_FALLBACK",
        "LLM_MAX_ATTEMPTS_PER_MODEL",
        "LLM_BACKOFF_BASE_SECONDS",
        "LLM_CIRCUIT_BREAKER_SECONDS",
        "CRITIC_LLM_MODE",
    ):
        monkeypatch.setenv(var, "")


class _StepClient:
    """Multi-call fake client tracking requested models and scripted outcomes."""

    def __init__(self, handler) -> None:
        self._handler = handler
        self.calls: list[dict[str, Any]] = []
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        result = self._handler(len(self.calls), kwargs)
        if isinstance(result, Exception):
            raise result
        return SimpleNamespace(content=[SimpleNamespace(text=str(result))])


def _json_validator(raw: str) -> dict[str, Any]:
    parsed = json.loads(extract_json_text(raw))
    if not isinstance(parsed, dict) or "ok" not in parsed:
        raise ValueError("Missing required field 'ok'")
    return parsed


def _repair_prompt(user_prompt: str, raw: str, err: Exception) -> str:
    return f"{user_prompt}\nERROR:{err}\nPREV:{raw}\nReturn valid JSON."


def test_1_primary_gemini_succeeds_after_two_503s(monkeypatch: pytest.MonkeyPatch) -> None:
    """Primary Gemini fails 503 twice, succeeds on 3rd attempt; OpenRouter never called; fallback_used=False."""
    monkeypatch.setenv("LLM_PROVIDER_CHAIN", "gemini,openrouter")
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaFakeTestKey1234567890")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-v1-FakeOpenRouterKey12345")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    monkeypatch.setenv("OPENROUTER_MODELS", "nvidia/nemotron-3-ultra-550b-a55b:free")
    monkeypatch.setenv("LLM_MAX_ATTEMPTS_PER_MODEL", "3")
    monkeypatch.setenv("LLM_BACKOFF_BASE_SECONDS", "2")

    sleeps: list[float] = []
    gem_client = _StepClient(
        lambda idx, _: _FakeHttpError(503, "UNAVAILABLE")
        if idx <= 2
        else '{"ok": true}'
    )
    or_client = _StepClient(lambda *_: '{"ok": false}')

    res = execute_llm_with_fallback(
        system_prompt="Return JSON.",
        user_prompt="Hello",
        validate_fn=_json_validator,
        repair_prompt_builder=_repair_prompt,
        provider_clients={"gemini": gem_client, "openrouter": or_client},
        sleep_fn=sleeps.append,
        jitter_fn=lambda lo, hi: 1.0,
    )

    assert len(gem_client.calls) == 3
    assert len(or_client.calls) == 0
    assert res.llm_info.provider == "gemini"
    assert res.llm_info.model == "gemini-3.5-flash-lite"
    assert res.llm_info.attempts == 3
    assert res.llm_info.fallback_used is False
    assert sleeps == [2.0, 4.0]


def test_2_primary_gemini_and_fallback_fail_then_openrouter_succeeds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Gemini primary -> Gemini fallback -> OpenRouter model order, exact counts, fallback_used=True."""
    monkeypatch.setenv("LLM_PROVIDER_CHAIN", "gemini,openrouter")
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaFakeTestKey1234567890")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-v1-FakeOpenRouterKey12345")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-primary-m")
    monkeypatch.setenv("GEMINI_FALLBACK_MODEL", "gemini-fallback-m")
    monkeypatch.setenv(
        "OPENROUTER_MODELS",
        "nvidia/nemotron-3-ultra-550b-a55b:free,nvidia/nemotron-3.5-lightning:free",
    )
    monkeypatch.setenv("LLM_MAX_ATTEMPTS_PER_MODEL", "2")
    monkeypatch.setenv("LLM_BACKOFF_BASE_SECONDS", "0")

    order: list[str] = []

    def _gem_handler(_idx: int, kw: dict[str, Any]) -> Any:
        order.append(f"gemini:{kw['model']}")
        return _FakeHttpError(503, "UNAVAILABLE")

    def _or_handler(_idx: int, kw: dict[str, Any]) -> Any:
        order.append(f"openrouter:{kw['model']}")
        return '{"ok": "from_openrouter"}'

    res = execute_llm_with_fallback(
        system_prompt="Return JSON.",
        user_prompt="Hello",
        validate_fn=_json_validator,
        repair_prompt_builder=_repair_prompt,
        provider_clients={
            "gemini": _StepClient(_gem_handler),
            "openrouter": _StepClient(_or_handler),
        },
        sleep_fn=lambda _: None,
    )

    assert order == [
        "gemini:gemini-primary-m",
        "gemini:gemini-primary-m",
        "gemini:gemini-fallback-m",
        "gemini:gemini-fallback-m",
        "openrouter:nvidia/nemotron-3-ultra-550b-a55b:free",
    ]
    assert res.llm_info.provider == "openrouter"
    assert res.llm_info.model == "nvidia/nemotron-3-ultra-550b-a55b:free"
    assert res.llm_info.attempts == 5
    assert res.llm_info.fallback_used is True


@pytest.mark.parametrize("status_code", [400, 401, 403, 404])
def test_3_non_retryable_errors_fail_fast_and_disable_permanently(
    status_code: int, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """HTTP 400/401/403/404 never retry, disable model permanently (not 60s breaker), and report in /llm/status."""
    secret_key = "AIzaVerySecretGeminiCredential9999"
    monkeypatch.setenv("LLM_PROVIDER_CHAIN", "gemini,openrouter")
    monkeypatch.setenv("GEMINI_API_KEY", secret_key)
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-v1-FakeOpenRouterKey12345")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-primary-m")
    monkeypatch.setenv("OPENROUTER_MODELS", "nvidia/nemotron-3-ultra-550b-a55b:free")
    monkeypatch.setenv("LLM_MAX_ATTEMPTS_PER_MODEL", "3")
    monkeypatch.setenv("LLM_CIRCUIT_BREAKER_SECONDS", "60")

    now_mono = [100.0]
    clock = lambda: now_mono[0]

    gem_client = _StepClient(
        lambda *_: _FakeHttpError(status_code, f"bad request Bearer {secret_key}")
    )
    or_client = _StepClient(lambda *_: '{"ok": true}')

    with caplog.at_level(logging.WARNING):
        res = execute_llm_with_fallback(
            system_prompt="Return JSON.",
            user_prompt="Hello",
            validate_fn=_json_validator,
            provider_clients={"gemini": gem_client, "openrouter": or_client},
            sleep_fn=lambda _: None,
            clock=clock,
        )

    assert len(gem_client.calls) == 1  # ZERO retries!
    assert len(or_client.calls) == 1
    assert res.llm_info.provider == "openrouter"
    assert res.llm_info.fallback_used is True
    assert res.llm_info.is_free_model is True
    assert secret_key not in caplog.text

    # Advance well past 60s circuit breaker: permanent error model MUST stay disabled!
    now_mono[0] = 500.0
    res2 = execute_llm_with_fallback(
        system_prompt="Return JSON.",
        user_prompt="Hello again",
        validate_fn=_json_validator,
        provider_clients={"gemini": gem_client, "openrouter": or_client},
        sleep_fn=lambda _: None,
        clock=clock,
    )
    assert len(gem_client.calls) == 1  # Skipped without calling Gemini again!
    assert len(or_client.calls) == 2
    assert res2.llm_info.fallback_used is True

    status_payload = get_llm_status(clock=clock)
    gem_status = next(m for m in status_payload["models"] if m["provider"] == "gemini")
    assert gem_status["disabled"] is True
    assert gem_status["eligible"] is False
    assert gem_status["status"] == f"disabled (permanent error: {status_code})"
    or_status = next(m for m in status_payload["models"] if m["provider"] == "openrouter")
    # Neither verified in this unit test -> never claims "Ready"
    assert or_status["status"] == "unverified"


def test_4_retry_after_cap_and_jitter_with_mocked_sleep(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Honor Retry-After (bounded by cap), apply exponential backoff + jitter using mocked sleep."""
    monkeypatch.setenv("LLM_PROVIDER_CHAIN", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaFakeTestKey1234567890")
    monkeypatch.setenv("LLM_MAX_ATTEMPTS_PER_MODEL", "3")
    monkeypatch.setenv("LLM_BACKOFF_BASE_SECONDS", "20")

    sleeps: list[float] = []
    gem_client = _StepClient(
        lambda idx, _: (
            _FakeHttpError(429, "rate limit", headers={"Retry-After": "7"})
            if idx == 1
            else (_FakeHttpError(503, "busy") if idx == 2 else '{"ok": true}')
        )
    )
    jitter_calls: list[tuple[float, float]] = []

    def _jitter(lo: float, hi: float) -> float:
        jitter_calls.append((lo, hi))
        return 1.1

    res = execute_llm_with_fallback(
        system_prompt="Return JSON.",
        user_prompt="Hi",
        validate_fn=_json_validator,
        provider_clients={"gemini": gem_client},
        sleep_fn=sleeps.append,
        jitter_fn=_jitter,
    )

    assert res.llm_info.attempts == 3
    # Attempt 1 honored Retry-After=7.0; attempt 2 had base*2=40 capped at 30.0 even after jitter!
    assert sleeps[0] == 7.0
    assert sleeps[1] == 30.0
    assert len(jitter_calls) == 1


def test_5_circuit_breaker_skips_failed_model_and_recovers_after_cooldown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Transient exhaustion opens only failed model's circuit until cooldown expires, then resets on success."""
    monkeypatch.setenv("LLM_PROVIDER_CHAIN", "gemini,openrouter")
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaFakeTestKey1234567890")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-v1-FakeOpenRouterKey12345")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-primary-m")
    monkeypatch.setenv("OPENROUTER_MODELS", "nvidia/nemotron-3-ultra-550b-a55b:free")
    monkeypatch.setenv("LLM_MAX_ATTEMPTS_PER_MODEL", "2")
    monkeypatch.setenv("LLM_CIRCUIT_BREAKER_SECONDS", "60")
    monkeypatch.setenv("LLM_BACKOFF_BASE_SECONDS", "0")

    now_mono = [100.0]
    clock = lambda: now_mono[0]

    fail_gemini = [True]
    gem_client = _StepClient(
        lambda *_: _FakeHttpError(503, "down") if fail_gemini[0] else '{"ok": "gemini_back"}'
    )
    or_client = _StepClient(lambda *_: '{"ok": "openrouter"}')

    # Request 1: Gemini fails 2x -> opens Gemini circuit until 160.0 -> OpenRouter succeeds
    r1 = execute_llm_with_fallback(
        system_prompt="JSON",
        user_prompt="Q1",
        validate_fn=_json_validator,
        provider_clients={"gemini": gem_client, "openrouter": or_client},
        sleep_fn=lambda _: None,
        clock=clock,
    )
    assert r1.llm_info.provider == "openrouter"
    assert len(gem_client.calls) == 2
    assert CIRCUIT_REGISTRY.is_open("openrouter", "nvidia/nemotron-3-ultra-550b-a55b:free", clock)[0] is False

    # Request 2 at t=130.0: Gemini circuit STILL open -> Gemini skipped immediately (0 new calls!)
    now_mono[0] = 130.0
    r2 = execute_llm_with_fallback(
        system_prompt="JSON",
        user_prompt="Q2",
        validate_fn=_json_validator,
        provider_clients={"gemini": gem_client, "openrouter": or_client},
        sleep_fn=lambda _: None,
        clock=clock,
    )
    assert r2.llm_info.provider == "openrouter"
    assert r2.llm_info.fallback_used is True
    assert len(gem_client.calls) == 2  # Still 2!
    assert len(or_client.calls) == 2

    # Request 3 at t=165.0 (>60s later): Gemini recovered -> circuit allows retry and resets!
    now_mono[0] = 165.0
    fail_gemini[0] = False
    r3 = execute_llm_with_fallback(
        system_prompt="JSON",
        user_prompt="Q3",
        validate_fn=_json_validator,
        provider_clients={"gemini": gem_client, "openrouter": or_client},
        sleep_fn=lambda _: None,
        clock=clock,
    )
    assert r3.llm_info.provider == "gemini"
    assert r3.llm_info.fallback_used is False
    assert len(gem_client.calls) == 3
    assert CIRCUIT_REGISTRY.is_open("gemini", "gemini-primary-m", clock)[0] is False


def test_6_openrouter_json_think_fences_prose_and_single_repair_per_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test <think>, fences, prose around JSON, invalid JSON/Pydantic, empty output, & max 1 repair/model."""
    monkeypatch.setenv("LLM_PROVIDER_CHAIN", "openrouter")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-v1-FakeOpenRouterKey12345")
    monkeypatch.setenv(
        "OPENROUTER_MODELS",
        "nvidia/nemotron-3-ultra-550b-a55b:free,nvidia/nemotron-3.5-lightning:free",
    )
    monkeypatch.setenv("LLM_MAX_ATTEMPTS_PER_MODEL", "2")
    monkeypatch.setenv("LLM_BACKOFF_BASE_SECONDS", "0")

    # 6a. Unit checks of extract_json_text preserving braces inside valid strings
    wrapped = (
        "<think>\nLet me analyze } { carefully.\n</think>\n"
        "Here is your extracted JSON response:\n"
        "```json\n"
        '{"ok": true, "note": "Keep ordinary text {with braces} inside strings."}\n'
        "```\nThank you!"
    )
    extracted = extract_json_text(wrapped)
    assert json.loads(extracted) == {
        "ok": True,
        "note": "Keep ordinary text {with braces} inside strings.",
    }

    # 6b. Model 1: empty response -> 1 repair fails schema -> Model 2 succeeds on repair with <think>+prose
    calls_by_model: list[tuple[str, str]] = []

    def _mock_or_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        model = body["model"]
        user_msg = body["messages"][-1]["content"]
        calls_by_model.append((model, user_msg))

        if model == "nvidia/nemotron-3-ultra-550b-a55b:free":
            if "ERROR:" not in user_msg:
                return httpx.Response(200, json={"choices": [{"message": {"content": ""}}]})
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": '{"wrong_field": 123}'}}]},
            )
        # Second model returns invalid JSON first, then repaired JSON inside <think> + prose + fences!
        if "ERROR:" not in user_msg:
            return httpx.Response(
                200, json={"choices": [{"message": {"content": "{not json at all"}}]}
            )
        repaired_text = (
            "<think>retrying JSON carefully</think>\nSure:\n"
            '```json\n{"ok": "recovered"}\n```\nDone.'
        )
        return httpx.Response(
            200, json={"choices": [{"message": {"content": repaired_text}}]}
        )

    http_client = httpx.Client(transport=httpx.MockTransport(_mock_or_handler))
    or_adapter = OpenRouterClientAdapter(
        api_key="sk-or-v1-FakeOpenRouterKey12345", http_client=http_client
    )

    res = execute_llm_with_fallback(
        system_prompt="Return JSON.",
        user_prompt="Extract",
        validate_fn=_json_validator,
        repair_prompt_builder=_repair_prompt,
        provider_clients={"openrouter": or_adapter},
        sleep_fn=lambda _: None,
    )

    assert res.parsed == {"ok": "recovered"}
    assert res.llm_info.model == "nvidia/nemotron-3.5-lightning:free"
    # Model 1 got original + 1 repair (=2 calls), then stopped & moved to Model 2 (original + 1 repair = 2 calls)
    m1_calls = [c for c in calls_by_model if c[0] == "nvidia/nemotron-3-ultra-550b-a55b:free"]
    m2_calls = [c for c in calls_by_model if c[0] == "nvidia/nemotron-3.5-lightning:free"]
    assert len(m1_calls) == 2
    assert len(m2_calls) == 2
    assert "ERROR:" in m2_calls[1][1]


def _make_temp_pg_session() -> tuple[Session, str, Any, str]:
    from truthguard.ledger.db import get_database_url

    base_url = make_url(get_database_url())
    tmp_db = f"truthguard_llmtest_{uuid.uuid4().hex[:8]}"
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


def _drop_temp_pg(session: Session, tmp_db: str, engine: Any, base_url_str: str) -> None:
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


def _seed_leave_doc(session: Session) -> tuple[Claim, Document]:
    doc_text = "Leave Policy 2026\nFull-time employees receive 20 days of annual leave per calendar year."
    doc = Document(
        title="Leave Policy 2026",
        issuer="HR",
        doc_type="policy",
        issue_date=date(2026, 1, 1),
        effective_date=date(2026, 1, 1),
        content_hash=f"hash_{uuid.uuid4().hex[:8]}",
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
        section_title="Leave",
        embedding=embed([doc_text])[0],
    )
    session.add(chunk)
    session.flush()
    quote = "Full-time employees receive 20 days of annual leave per calendar year."
    start = doc_text.index(quote)
    cl = Claim(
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
    session.add(cl)
    session.commit()
    return cl, doc


def test_7_all_providers_fail_503_and_critic_degrades_gracefully(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When all providers fail, /ask and /synthesize return 503 busy msg, while Critic degrades with WARNING."""
    monkeypatch.setenv("LLM_PROVIDER_CHAIN", "gemini,openrouter")
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaFakeTestKey1234567890")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-v1-FakeOpenRouterKey12345")
    monkeypatch.setenv("LLM_MAX_ATTEMPTS_PER_MODEL", "1")
    monkeypatch.setenv("LLM_BACKOFF_BASE_SECONDS", "0")
    monkeypatch.setenv("CRITIC_LLM_MODE", "hybrid")

    session, tmp_db, engine, base_url_str = _make_temp_pg_session()
    try:
        cl, doc = _seed_leave_doc(session)

        def _override_db():
            yield session

        always_503 = MultiProviderClients(
            {
                "gemini": _StepClient(lambda *_: _FakeHttpError(503, "GEMINI DOWN SECRET_STACK")),
                "openrouter": _StepClient(lambda *_: _FakeHttpError(503, "OPENROUTER DOWN")),
            }
        )
        app.dependency_overrides[get_db] = _override_db
        app.dependency_overrides[get_synth_client] = lambda: always_503
        app.dependency_overrides[get_critic_client] = lambda: always_503

        client = TestClient(app)
        resp_ask = client.post(
            "/ask", json={"question": "How many days of annual leave?", "as_of": "2026-06-01"}
        )
        assert resp_ask.status_code == 503
        assert resp_ask.json() == {"detail": USER_FRIENDLY_BUSY_MESSAGE}
        assert "SECRET_STACK" not in resp_ask.text

        CIRCUIT_REGISTRY.clear()
        resp_syn = client.post(
            "/synthesize",
            json={"question": "How many days of annual leave?", "as_of": "2026-06-01"},
        )
        assert resp_syn.status_code == 503
        assert resp_syn.json() == {"detail": USER_FRIENDLY_BUSY_MESSAGE}

        # Critic directly: code checks still pass, optional LLM unavailable emits WARNING and never fails /ask logic
        CIRCUIT_REGISTRY.clear()
        draft = DraftAnswer(
            question="How many days of annual leave?",
            as_of=date(2026, 6, 1),
            asker_scope="full-time",
            round=1,
            status="DRAFT",
            claims=[
                AnswerClaim(
                    answer_claim_id="a1",
                    statement="Full-time employees receive 20 days of annual leave per calendar year.",
                    ledger_key=("full-time employee", "annual_leave_days"),
                    value="20",
                    unit="days",
                    source_ids=[str(cl.claim_id)],
                )
            ],
            evidence={
                str(cl.claim_id): EvidenceRecord(
                    claim_id=str(cl.claim_id),
                    text=cl.claim_text,
                    subject=cl.subject,
                    attribute=cl.predicate,
                    value=cl.value,
                    unit=cl.unit,
                    scope=cl.scope,
                    doc_title=doc.title,
                    page=1,
                    quote=cl.quote,
                    start_char=cl.start_char,
                    end_char=cl.end_char,
                    authority_tier=2,
                    status="approved",
                    effective_from=date(2026, 1, 1),
                    effective_window="2026-01-01 -> open",
                )
            },
            model="gemini-3.5-flash-lite",
            provider="gemini",
        )
        ret = RetrievalResult(
            query_plan=QueryPlan(
                original_question="How many days of annual leave?",
                normalized_question="how many days of annual leave",
                as_of=date(2026, 6, 1),
                asker_scope="full-time",
                candidate_keys=[LedgerKey(subject=cl.subject, attribute=cl.predicate, score=0.95)],
            ),
            claims=[
                RetrievedClaim(
                    claim_id=str(cl.claim_id),
                    claim_text=cl.claim_text,
                    subject=cl.subject,
                    attribute=cl.predicate,
                    value=cl.value,
                    unit=cl.unit,
                    scope=cl.scope,
                    effective_from=date(2026, 1, 1),
                    authority_tier=2,
                    status="approved",
                    quote=cl.quote,
                    start_char=cl.start_char,
                    end_char=cl.end_char,
                    page=1,
                    doc_id=str(doc.doc_id),
                    doc_title=doc.title,
                    doc_issue_date=date(2026, 1, 1),
                    fused_score=0.05,
                    matched_by=["key", "vector"],
                )
            ],
        )
        rep = critique(
            draft,
            ret,
            session,
            client=always_503,
            settings=CriticSettings(
                llm_mode="hybrid",
                max_llm_calls_per_run=3,
                counter_query_max=8,
                nli_model="cross-encoder/nli-deberta-v3-small",
                nli_entail_min=0.65,
                nli_contra_min=0.50,
                nli_cache_dir=".cache/critic_nli_test",
            ),
        )
        assert rep.passed is True  # Mandatory checks all passed!
        assert any(f.severity == "WARNING" and "unavailable" in f.message.lower() for f in rep.findings)
    finally:
        app.dependency_overrides.clear()
        _drop_temp_pg(session, tmp_db, engine, base_url_str)


def test_8_free_fallback_disabled_blocks_openrouter_free_models(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When LLM_ALLOW_FREE_FALLBACK=false, free OpenRouter models are never called; paid/Anthropic work."""
    monkeypatch.setenv("LLM_PROVIDER_CHAIN", "gemini,openrouter,anthropic")
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaFakeTestKey1234567890")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-v1-FakeOpenRouterKey12345")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-api03-FakeAnthropicKey12345")
    monkeypatch.setenv("OPENROUTER_MODELS", "nvidia/nemotron-3-ultra-550b-a55b:free")
    monkeypatch.setenv("LLM_ALLOW_FREE_FALLBACK", "false")
    monkeypatch.setenv("LLM_MAX_ATTEMPTS_PER_MODEL", "1")

    gem_client = _StepClient(lambda *_: _FakeHttpError(503, "busy"))
    or_client = _StepClient(lambda *_: '{"ok": "should_never_run"}')
    anth_client = _StepClient(lambda *_: '{"ok": "from_anthropic"}')

    res = execute_llm_with_fallback(
        system_prompt="JSON",
        user_prompt="Hi",
        validate_fn=_json_validator,
        provider_clients={"gemini": gem_client, "openrouter": or_client, "anthropic": anth_client},
        sleep_fn=lambda _: None,
    )
    assert len(or_client.calls) == 0
    assert len(anth_client.calls) == 1
    assert res.llm_info.provider == "anthropic"
    assert res.llm_info.fallback_used is True


def test_9_cache_isolation_across_providers_and_models(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Cache keys must differ across providers AND models; backup cache never pollutes primary."""
    k_gem = proposer_cache_key("sample text", "model-x", provider="gemini")
    k_or = proposer_cache_key("sample text", "model-x", provider="openrouter")
    k_or2 = proposer_cache_key("sample text", "model-y", provider="openrouter")
    assert len({k_gem, k_or, k_or2}) == 3

    sk_gem = synth_cache_key("prompt", "model-x", provider="gemini")
    sk_or = synth_cache_key("prompt", "model-x", provider="openrouter")
    sk_or2 = synth_cache_key("prompt", "model-y", provider="openrouter")
    assert len({sk_gem, sk_or, sk_or2}) == 3

    # Also test provider-ordering rules cleanly
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")
    monkeypatch.setenv("OPENROUTER_API_KEY", "")
    assert resolve_provider_chain() == ["anthropic"]

    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-api03-FakeAnthropicKey12345")
    monkeypatch.setenv("LLM_PROVIDER_CHAIN", "gemini,openrouter")
    assert resolve_provider_chain() == ["gemini", "openrouter", "anthropic"]

    monkeypatch.setenv("LLM_PROVIDER_CHAIN", "openrouter,gemini")
    assert resolve_provider_chain()[0] == "openrouter"

    monkeypatch.setenv("LLM_PROVIDER", "")
    monkeypatch.setenv("LLM_PROVIDER_CHAIN", "")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")
    assert resolve_provider_chain() == ["gemini", "openrouter"]


def test_10_secret_protection_and_no_prompt_or_doc_leak_in_logs(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Logs must never contain API keys, full prompts, or confidential document contents."""
    gem_secret = "AIzaUltraSecretGeminiKey_DO_NOT_LEAK"
    or_secret = "sk-or-v1-UltraSecretOpenRouter_DO_NOT_LEAK"
    doc_secret = "CONFIDENTIAL_BOARD_COMPENSATION_991188"
    monkeypatch.setenv("LLM_PROVIDER_CHAIN", "gemini,openrouter")
    monkeypatch.setenv("GEMINI_API_KEY", gem_secret)
    monkeypatch.setenv("OPENROUTER_API_KEY", or_secret)
    monkeypatch.setenv("LLM_MAX_ATTEMPTS_PER_MODEL", "1")
    monkeypatch.setenv("LLM_BACKOFF_BASE_SECONDS", "0")

    fake_clients = MultiProviderClients(
        {
            "gemini": _StepClient(
                lambda *_: _FakeHttpError(
                    401, f"Invalid key Bearer {gem_secret} prompt={doc_secret}"
                )
            ),
            "openrouter": _StepClient(
                lambda *_: json.dumps(
                    {
                        "claims": [
                            {
                                "claim_text": f"Executive rule {doc_secret}.",
                                "subject": "executive",
                                "predicate": "rule",
                                "value": "991188",
                                "quote": f"Secret {doc_secret}.",
                                "qualifiers": {},
                            }
                        ]
                    }
                )
            ),
        }
    )

    with caplog.at_level(logging.DEBUG):
        claims = propose_claims(
            f"Secret {doc_secret}.",
            doc_meta={"title": "Confidential Memo"},
            client=fake_clients,
            use_cache=False,
        )

    assert len(claims) == 1
    assert isinstance(claims[0], ProposedClaim)
    joined = caplog.text
    assert gem_secret not in joined
    assert or_secret not in joined
    assert doc_secret not in joined


def test_11_gemini_503_ask_simulation_openrouter_catalog_and_llm_status(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Part G offline integration: mocked Gemini 503 -> OpenRouter HTTP -> verified /ask & /llm/status."""
    monkeypatch.setenv("LLM_PROVIDER_CHAIN", "gemini,openrouter")
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaFakeTestKey1234567890")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-v1-FakeOpenRouterKey12345")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    monkeypatch.setenv(
        "OPENROUTER_MODELS",
        "nvidia/nemotron-3-ultra-550b-a55b:free,nvidia/nemotron-nano-9b-v2:free",
    )
    monkeypatch.setenv("LLM_MAX_ATTEMPTS_PER_MODEL", "1")
    monkeypatch.setenv("LLM_BACKOFF_BASE_SECONDS", "0")
    monkeypatch.setenv("CRITIC_LLM_MODE", "off")

    # 1. Verify OpenRouter /models catalog handling (available free vs unavailable replacement)
    def _catalog_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "data": [
                    {
                        "id": "nvidia/nemotron-3-ultra-550b-a55b:free",
                        "pricing": {"prompt": "0", "completion": "0"},
                        "context_length": 1000000,
                        "architecture": {"modality": "text->text", "input_modalities": ["text"]},
                        "supported_parameters": ["temperature", "max_tokens", "reasoning"],
                    },
                    {
                        "id": "nvidia/nemotron-3.5-super-vl:free",
                        "pricing": {"prompt": "0", "completion": "0"},
                        "context_length": 1000000,
                        "architecture": {
                            "modality": "text+image+video->text",
                            "input_modalities": ["text", "image", "video"],
                        },
                        "supported_parameters": ["structured_outputs", "response_format"],
                    },
                    {
                        "id": "nvidia/nemotron-3.5-lightning:free",
                        "pricing": {"prompt": "0", "completion": "0"},
                        "context_length": 1000000,
                        "architecture": {"modality": "text->text", "input_modalities": ["text"]},
                        "supported_parameters": ["temperature", "max_tokens", "reasoning"],
                    },
                ]
            },
        )

    cat_res = verify_openrouter_models(
        http_client=httpx.Client(transport=httpx.MockTransport(_catalog_handler))
    )
    assert cat_res["verified"] is True
    assert cat_res["suggested_replacements"] == ["nvidia/nemotron-3.5-lightning:free"]

    # 2. Gemini 503 -> OpenRouter fallback during real FastAPI POST /ask
    session, tmp_db, engine, base_url_str = _make_temp_pg_session()
    try:
        _seed_leave_doc(session)

        def _or_chat_handler(request: httpx.Request) -> httpx.Response:
            payload = {
                "claims": [
                    {
                        "statement": "Full-time employees receive 20 days of annual leave per calendar year.",
                        "ledger_key": ["full-time employee", "annual_leave_days"],
                        "value": "20",
                        "unit": "days",
                        "kind": "fact",
                        "sources": ["S1"],
                    }
                ]
            }
            content = f"<think>Verified S1 citation cleanly.</think>\n```json\n{json.dumps(payload)}\n```"
            return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

        or_adapter = OpenRouterClientAdapter(
            api_key="sk-or-v1-FakeOpenRouterKey12345",
            http_client=httpx.Client(transport=httpx.MockTransport(_or_chat_handler)),
        )
        gem_503 = _StepClient(lambda *_: _FakeHttpError(503, "UNAVAILABLE: high demand"))

        def _override_db():
            yield session

        app.dependency_overrides[get_db] = _override_db
        app.dependency_overrides[get_synth_client] = lambda: MultiProviderClients(
            {"gemini": gem_503, "openrouter": or_adapter}
        )

        client = TestClient(app)
        resp = client.post(
            "/ask",
            json={
                "question": "How many days of annual leave does a full-time employee get?",
                "as_of": "2026-06-01",
                "asker_scope": "full-time",
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "CLEAN"
        assert body["llm_info"]["provider"] == "openrouter"
        assert body["llm_info"]["model"] == "nvidia/nemotron-3-ultra-550b-a55b:free"
        assert body["llm_info"]["fallback_used"] is True
        assert body["final_draft"]["provider"] == "openrouter"
        assert body["final_draft"]["model"] == "nvidia/nemotron-3-ultra-550b-a55b:free"
        assert body["per_claim_status"] == {"a1": "verified"}

        # Check GET /llm/status reflects open Gemini circuit & ready OpenRouter without exposing secrets
        st_resp = client.get("/llm/status")
        assert st_resp.status_code == 200
        st_json = st_resp.json()
        assert st_json["provider_chain"] == ["gemini", "openrouter"]
        gem_row = next(m for m in st_json["models"] if m["provider"] == "gemini")
        assert gem_row["circuit_open"] is True
        assert gem_row["open_remaining_seconds"] > 0
        or_row = next(
            m
            for m in st_json["models"]
            if m["model"] == "nvidia/nemotron-3-ultra-550b-a55b:free"
        )
        assert or_row["circuit_open"] is False
        assert "AIzaFakeTestKey" not in st_resp.text
        assert "FakeOpenRouterKey" not in st_resp.text
    finally:
        app.dependency_overrides.clear()
        _drop_temp_pg(session, tmp_db, engine, base_url_str)


def test_12_startup_skips_vl_and_image_input_and_disables_missing_gemini(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Startup verification skips '-vl' & image-input OpenRouter models and disables missing Gemini slugs."""
    reset_llm_verification_caches()
    CIRCUIT_REGISTRY.clear()
    monkeypatch.setenv("LLM_PROVIDER_CHAIN", "gemini,openrouter")
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaFakeTestKey1234567890")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-v1-FakeOpenRouterKey12345")
    monkeypatch.setenv("GEMINI_MODEL", "nonexistent-gemini-99")
    monkeypatch.setenv(
        "OPENROUTER_MODELS",
        "nvidia/nemotron-3.5-super-vl:free,vendor/multimodal-omni:free,nvidia/nemotron-3-ultra-550b-a55b:free",
    )

    fake_gem = SimpleNamespace(
        models=SimpleNamespace(
            list=lambda: [
                SimpleNamespace(
                    name="models/gemini-3.5-flash-lite",
                    supported_actions=["generateContent"],
                )
            ]
        )
    )
    gem_res = verify_gemini_models(genai_client=fake_gem)
    assert gem_res["verified"] is True

    def _catalog_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "data": [
                    {
                        "id": "nvidia/nemotron-3.5-super-vl:free",
                        "pricing": {"prompt": "0", "completion": "0"},
                        "architecture": {
                            "modality": "text+image->text",
                            "input_modalities": ["text", "image"],
                        },
                    },
                    {
                        "id": "vendor/multimodal-omni:free",
                        "pricing": {"prompt": "0", "completion": "0"},
                        "architecture": {
                            "modality": "text+image+audio->text",
                            "input_modalities": ["text", "image", "audio"],
                        },
                    },
                    {
                        "id": "nvidia/nemotron-3-ultra-550b-a55b:free",
                        "pricing": {"prompt": "0", "completion": "0"},
                        "architecture": {
                            "modality": "text->text",
                            "input_modalities": ["text"],
                        },
                    },
                ]
            },
        )

    or_res = verify_openrouter_models(
        http_client=httpx.Client(transport=httpx.MockTransport(_catalog_handler))
    )
    assert or_res["verified"] is True

    # Default chain removes gemini-2.5-flash when unset
    monkeypatch.setenv("GEMINI_MODEL", "")
    assert "gemini-2.5-flash" not in get_llm_settings().gemini_model
    assert get_llm_settings().gemini_fallback_model is None
    monkeypatch.setenv("GEMINI_MODEL", "nonexistent-gemini-99")

    st = get_llm_status()
    by_model = {m["model"]: m for m in st["models"]}
    assert by_model["nonexistent-gemini-99"]["disabled"] is True
    assert by_model["nonexistent-gemini-99"]["eligible"] is False
    assert "disabled" in by_model["nonexistent-gemini-99"]["status"].lower()

    assert by_model["nvidia/nemotron-3.5-super-vl:free"]["disabled"] is True
    assert by_model["nvidia/nemotron-3.5-super-vl:free"]["eligible"] is False
    assert by_model["vendor/multimodal-omni:free"]["disabled"] is True
    assert by_model["vendor/multimodal-omni:free"]["eligible"] is False

    assert by_model["nvidia/nemotron-3-ultra-550b-a55b:free"]["eligible"] is True
    assert by_model["nvidia/nemotron-3-ultra-550b-a55b:free"]["verified"] is True
    assert by_model["nvidia/nemotron-3-ultra-550b-a55b:free"]["status"] == "Ready"
