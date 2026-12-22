"""Unit tests for the Gemini LLM provider path in truthguard.ingestion.proposer."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from truthguard.ingestion.proposer import (
    SYSTEM_PROMPT,
    GeminiClientAdapter,
    _get_default_client,
    _get_provider_and_model,
    propose_claims,
)


class _FakeGenAIModels:
    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def generate_content(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        text = self._responses.pop(0)
        return SimpleNamespace(text=text)


class _FakeGenAIClient:
    def __init__(self, responses: list[str]) -> None:
        self.models = _FakeGenAIModels(responses)


def test_gemini_propose_claims_json_and_cache(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-2.5-flash")

    canned = json.dumps(
        {
            "claims": [
                {
                    "claim_text": "UG students must maintain 75% attendance.",
                    "subject": "UG students",
                    "predicate": "minimum_attendance",
                    "value": "75%",
                    "quote": "All UG students must maintain 75% attendance.",
                    "qualifiers": {},
                    "supersedes_hint": None,
                }
            ]
        }
    )
    fake_genai = _FakeGenAIClient([canned])
    adapter = GeminiClientAdapter(genai_client=fake_genai)

    chunk_text = "All UG students must maintain 75% attendance."
    claims = propose_claims(
        chunk_text,
        doc_meta={"title": "Attendance Circular"},
        client=adapter,
        cache_dir=tmp_path,
        use_cache=True,
    )

    assert len(claims) == 1
    assert claims[0].value == "75%"
    assert len(fake_genai.models.calls) == 1

    call_kwargs = fake_genai.models.calls[0]
    assert call_kwargs["model"] == "gemini-2.5-flash"
    assert call_kwargs["config"].temperature == 0
    assert call_kwargs["config"].response_mime_type == "application/json"
    assert call_kwargs["config"].system_instruction == SYSTEM_PROMPT

    # Second call hits disk cache without invoking Gemini again
    cached_claims = propose_claims(
        chunk_text,
        doc_meta={"title": "Attendance Circular"},
        client=adapter,
        cache_dir=tmp_path,
        use_cache=True,
    )
    assert len(cached_claims) == 1
    assert len(fake_genai.models.calls) == 1


def test_gemini_missing_api_key_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-2.5-flash")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "")

    provider, model = _get_provider_and_model()
    assert provider == "gemini"
    assert model == "gemini-2.5-flash"

    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        _get_default_client("gemini")


def test_invalid_llm_provider_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "unknown_provider")
    with pytest.raises(ValueError, match="Unsupported LLM_PROVIDER"):
        _get_provider_and_model()
