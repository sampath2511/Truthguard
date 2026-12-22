"""LLM-based atomic claim proposer with strict JSON validation, retry, and disk cache."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel, Field

from truthguard.llm_provider import (
    CIRCUIT_REGISTRY,
    DEFAULT_GEMINI_MODEL,
    DEFAULT_LLM_MODEL,
    DEFAULT_LLM_PROVIDER,
    GeminiClientAdapter,
    LLMInfo,
    MultiProviderClients,
    OpenRouterClientAdapter,
    ProviderUnavailable,
    _GeminiMessagesProxy,
    _build_provider_client,
    _load_env,
    build_model_candidates,
    execute_llm_with_fallback,
    extract_json_text,
    get_llm_settings,
    is_real_api_key,
    strip_markdown_fences as _strip_markdown_fences,
)

logger = logging.getLogger(__name__)

PROMPT_VERSION = "v1.0"
DEFAULT_CACHE_DIR = ".cache/proposer"

SYSTEM_PROMPT = """You are a strict fact-extraction engine for TruthGuard.
Your job is to extract atomic, verifiable claims from a single document chunk.

RULES:
1. Atomic claims: Each claim must express ONE single fact. Do not combine multiple numbers, dates, or rules into one claim.
2. Verbatim quotes: Copy `quote` character-for-character from the input chunk. Never paraphrase, fix typos, or truncate words in the quote.
3. Explicit facts only: Extract ONLY what is explicitly stated in the chunk. Never infer, extrapolate, or assume unstated details.
4. Supersession / cancellation: If a sentence states that the document replaces, supersedes, cancels, or withdraws an earlier document or rule, put that referenced document title or reference number in `supersedes_hint` (otherwise null).
5. Output ONLY valid JSON matching: {"claims": [...]}. No markdown fences, no commentary.

Each claim object must have:
- "claim_text": concise standalone statement of the single fact
- "subject": normalized entity or group the claim applies to
- "predicate": short snake_case relation name (e.g., "minimum_attendance", "exam_fee", "payment_deadline", "supersedes_document")
- "value": the exact value, percentage, amount, or date
- "quote": exact verbatim substring from the chunk supporting the claim
- "qualifiers": optional dict of conditions/dates (default {})
- "supersedes_hint": referenced document title/ref if replacing/cancelling, else null
- "unit": optional unit string (e.g. "%", "Rs", "days"), else null
- "scope": optional applicability scope (e.g. "full-time", "UG", "contractor"), else null
- "effective_from": optional ISO date YYYY-MM-DD when the rule starts, else null
- "effective_to": optional ISO date YYYY-MM-DD when the rule ends, else null

FEW-SHOT EXAMPLE 1:
Input chunk:
"1. Attendance Requirement\nAll undergraduate (UG) students must maintain a minimum attendance requirement of 75% in each semester."
Output:
{"claims": [{"claim_text": "UG students must maintain a minimum attendance requirement of 75% per semester.", "subject": "UG students", "predicate": "minimum_attendance", "value": "75%", "quote": "All undergraduate (UG) students must maintain a minimum attendance requirement of 75% in each semester.", "qualifiers": {"period": "each semester"}, "supersedes_hint": null}]}

FEW-SHOT EXAMPLE 2:
Input chunk:
"This circular supersedes Attendance Circular 2022 (Ref: ACAD/ATT/2022/01) with immediate effect.\nThe semester examination fee is Rs 1200. Last date is 2024-04-15."
Output:
{"claims": [{"claim_text": "This circular supersedes Attendance Circular 2022.", "subject": "Attendance Circular 2024", "predicate": "supersedes_document", "value": "Attendance Circular 2022", "quote": "This circular supersedes Attendance Circular 2022 (Ref: ACAD/ATT/2022/01) with immediate effect.", "qualifiers": {}, "supersedes_hint": "Attendance Circular 2022 (Ref: ACAD/ATT/2022/01)"}, {"claim_text": "The semester examination fee is Rs 1200.", "subject": "semester examination fee", "predicate": "fee_amount", "value": "Rs 1200", "quote": "The semester examination fee is Rs 1200.", "qualifiers": {}, "supersedes_hint": null}, {"claim_text": "The last date for examination fee payment is 2024-04-15.", "subject": "examination fee payment", "predicate": "payment_deadline", "value": "2024-04-15", "quote": "Last date is 2024-04-15.", "qualifiers": {"deadline": "2024-04-15"}, "supersedes_hint": null}]}
"""


class Claim(BaseModel):
    """Single atomic claim proposed by the LLM."""

    claim_text: str
    subject: str
    predicate: str
    value: str
    quote: str
    qualifiers: dict[str, Any] = Field(default_factory=dict)
    supersedes_hint: Optional[str] = None
    unit: Optional[str] = None
    scope: Optional[str] = None
    effective_from: Optional[str] = None
    effective_to: Optional[str] = None


class Extraction(BaseModel):
    """Container for a list of proposed claims."""

    claims: list[Claim] = Field(default_factory=list)


def _get_provider_and_model() -> tuple[str, str]:
    """Resolve the primary LLM provider and model name from environment variables."""
    _load_env()
    raw_provider = os.getenv("LLM_PROVIDER", "").strip().lower()
    if raw_provider:
        if raw_provider not in {"anthropic", "gemini", "openrouter"}:
            raise ValueError(
                f"Unsupported LLM_PROVIDER={raw_provider!r}. Expected 'anthropic', 'gemini', or 'openrouter'."
            )
        provider = raw_provider
    else:
        cfg = get_llm_settings()
        provider = cfg.provider_chain[0] if cfg.provider_chain else "gemini"

    if provider == "anthropic":
        return provider, os.getenv("LLM_MODEL", DEFAULT_LLM_MODEL)
    if provider == "gemini":
        return provider, os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)
    cfg = get_llm_settings()
    first_or = cfg.openrouter_models[0] if cfg.openrouter_models else ""
    return provider, first_or


def _get_default_client(provider: str | None = None) -> Any:
    """Instantiate the default LLM client for the requested or configured primary provider."""
    _load_env()
    resolved_provider = (provider or "").strip().lower()
    if not resolved_provider:
        resolved_provider, _ = _get_provider_and_model()
    return _build_provider_client(resolved_provider)


def _cache_key(chunk_text: str, model: str, provider: str = "") -> str:
    """Compute SHA-256 cache key over provider, model, prompt version, and chunk text."""
    payload = f"{PROMPT_VERSION}\n{provider}\n{model}\n{chunk_text}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _load_from_cache(cache_dir: Path, key: str) -> list[Claim] | None:
    """Load cached Extraction from disk if present and valid."""
    path = cache_dir / f"{key}.json"
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        extraction = Extraction.model_validate(data)
        return extraction.claims
    except Exception as exc:
        logger.warning("Ignoring corrupt proposer cache entry %s: %s", path.name, exc)
        return None


def _save_to_cache(cache_dir: Path, key: str, extraction: Extraction) -> None:
    """Persist validated Extraction to disk cache."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"{key}.json"
    path.write_text(extraction.model_dump_json(indent=2), encoding="utf-8")


def _parse_extraction(raw_text: str) -> Extraction:
    """Strip <think>/fences, extract JSON, and validate against Extraction."""
    cleaned = extract_json_text(raw_text)
    parsed = json.loads(cleaned)
    return Extraction.model_validate(parsed)


def _build_repair_prompt(user_prompt: str, raw_text: str, err: Exception) -> str:
    return (
        f"{user_prompt}\n\n"
        f"Your previous output failed JSON/schema validation with error:\n{err}\n"
        f"Previous output:\n{raw_text}\n\n"
        'Fix the output and return ONLY valid JSON matching {"claims": [...]}.'
    )


def _build_user_prompt(chunk_text: str, doc_meta: dict[str, Any] | None = None) -> str:
    """Format document metadata and chunk text for the proposer prompt."""
    meta = doc_meta or {}
    meta_lines = [
        f"Title: {meta.get('title', 'Unknown')}",
        f"Issuer: {meta.get('issuer', 'Unknown')}",
        f"Issue Date: {meta.get('issue_date', 'Unknown')}",
        f"Effective Date: {meta.get('effective_date', 'Unknown')}",
    ]
    return (
        "Document Metadata:\n"
        + "\n".join(meta_lines)
        + "\n\nChunk Text:\n"
        + chunk_text
        + "\n\nExtract all explicit atomic claims as JSON:"
    )


def propose_claims(
    chunk_text: str,
    doc_meta: dict[str, Any] | None = None,
    client: Any | None = None,
    cache_dir: str | Path | None = None,
    use_cache: bool = True,
    llm_metadata_out: Optional[dict[str, Any]] = None,
) -> list[Claim]:
    """Propose atomic claims for `chunk_text` using the shared resilient provider layer.

    Uses ordered multi-provider fallback when `client` is omitted or MultiProviderClients.
    Caches validated extractions on disk isolated by (provider, model, prompt_version, chunk_text).
    """
    resolved_cache_dir = Path(
        cache_dir or os.getenv("PROPOSER_CACHE_DIR", DEFAULT_CACHE_DIR)
    )
    settings = get_llm_settings()

    if use_cache:
        if client is None:
            candidates = build_model_candidates(settings, require_configured_keys=True)
            eligible = [c for c in candidates if c.skip_reason is None]
            first_elig = eligible[0] if eligible else None
            for cand in eligible:
                is_open, _ = CIRCUIT_REGISTRY.is_open(cand.provider, cand.model, time.monotonic)
                if is_open:
                    continue
                ckey = _cache_key(chunk_text, cand.model, provider=cand.provider)
                cached = _load_from_cache(resolved_cache_dir, ckey)
                if cached is not None:
                    logger.debug("Proposer cache hit (%s/%s)", cand.provider, cand.model)
                    if llm_metadata_out is not None:
                        fb = bool(
                            first_elig
                            and (cand.provider != first_elig.provider or cand.model != first_elig.model)
                        )
                        llm_metadata_out["llm_info"] = LLMInfo(
                            provider=cand.provider,
                            model=cand.model,
                            fallback_used=fb,
                            attempts=0,
                            latency_ms=0.0,
                            primary_provider=first_elig.provider if first_elig else cand.provider,
                            primary_model=first_elig.model if first_elig else cand.model,
                        )
                    return cached
                break
        elif not isinstance(client, MultiProviderClients):
            prov_single, model_single = _get_provider_and_model()
            ckey = _cache_key(chunk_text, model_single, provider=prov_single)
            cached = _load_from_cache(resolved_cache_dir, ckey)
            if cached is not None:
                logger.debug("Proposer cache hit (%s/%s)", prov_single, model_single)
                if llm_metadata_out is not None:
                    llm_metadata_out["llm_info"] = LLMInfo(
                        provider=prov_single,
                        model=model_single,
                        fallback_used=False,
                        attempts=0,
                        latency_ms=0.0,
                        primary_provider=prov_single,
                        primary_model=model_single,
                    )
                return cached

    user_prompt = _build_user_prompt(chunk_text, doc_meta)
    exec_res = execute_llm_with_fallback(
        system_prompt=SYSTEM_PROMPT,
        user_prompt=user_prompt,
        validate_fn=_parse_extraction,
        repair_prompt_builder=_build_repair_prompt,
        max_tokens=2000,
        temperature=0.0,
        client=client,
        settings=settings,
        purpose="propose_claims",
    )
    extraction: Extraction = exec_res.parsed

    if use_cache:
        save_key = _cache_key(
            chunk_text, exec_res.llm_info.model, provider=exec_res.llm_info.provider
        )
        _save_to_cache(resolved_cache_dir, save_key, extraction)

    if llm_metadata_out is not None:
        llm_metadata_out["llm_info"] = exec_res.llm_info

    return extraction.claims


def retry_with_feedback(
    chunk_text: str,
    claim: Claim,
    reason: str,
    doc_meta: dict[str, Any] | None = None,
    client: Any | None = None,
) -> Optional[Claim]:
    """Ask the LLM to correct a single claim that failed deterministic verification."""
    prompt = (
        f"{_build_user_prompt(chunk_text, doc_meta)}\n\n"
        f"The following proposed claim failed verification with reason: {reason}\n"
        f"Failed claim JSON:\n{claim.model_dump_json()}\n\n"
        'Return ONLY valid JSON {"claims": [corrected_claim]} with an exact verbatim '
        'quote from the chunk, or {"claims": []} if the fact is not explicitly present.'
    )
    try:
        exec_res = execute_llm_with_fallback(
            system_prompt=SYSTEM_PROMPT,
            user_prompt=prompt,
            validate_fn=_parse_extraction,
            repair_prompt_builder=None,
            max_tokens=2000,
            temperature=0.0,
            client=client,
            purpose="retry_with_feedback",
        )
        extraction: Extraction = exec_res.parsed
        return extraction.claims[0] if extraction.claims else None
    except Exception as err:
        logger.warning("retry_with_feedback failed validation/provider: %s", err)
        return None
