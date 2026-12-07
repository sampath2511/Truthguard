"""LLM-based atomic claim proposer with strict JSON validation, retry, and disk cache."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

from dotenv import load_dotenv
from pydantic import BaseModel, Field, ValidationError

logger = logging.getLogger(__name__)

PROMPT_VERSION = "v1.0"
DEFAULT_LLM_PROVIDER = "anthropic"
DEFAULT_LLM_MODEL = "claude-haiku-5-5"
DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"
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


class Extraction(BaseModel):
    """Container for a list of proposed claims."""

    claims: list[Claim] = Field(default_factory=list)


def _strip_markdown_fences(raw: str) -> str:
    """Remove ```json ... ``` or ``` ... ``` fences if present."""
    text = raw.strip()
    fence_match = re.match(r"^```(?:json)?\s*\n?(.*?)\n?```$", text, re.DOTALL | re.IGNORECASE)
    if fence_match:
        return fence_match.group(1).strip()
    return text


def _load_env() -> None:
    """Load environment variables from .env without overriding shell-set env vars."""
    load_dotenv()
    pkg_env = Path(__file__).resolve().parent.parent / ".env"
    if pkg_env.exists():
        load_dotenv(dotenv_path=pkg_env, override=False)


class _GeminiMessagesProxy:
    """Exposes Anthropic-compatible `.messages.create(...)` over a google-genai client."""

    def __init__(self, genai_client: Any) -> None:
        self._client = genai_client

    def create(
        self,
        *,
        model: str,
        max_tokens: int,
        temperature: float,
        system: str,
        messages: list[dict[str, Any]],
    ) -> Any:
        from google.genai import types

        user_content = "\n".join(str(m.get("content", "")) for m in messages)
        config = types.GenerateContentConfig(
            system_instruction=system,
            temperature=temperature,
            max_output_tokens=max_tokens,
            response_mime_type="application/json",
        )
        response = self._client.models.generate_content(
            model=model,
            contents=user_content,
            config=config,
        )
        text = getattr(response, "text", None)
        if text is None:
            raise RuntimeError("Gemini returned an empty response.")
        return SimpleNamespace(content=[SimpleNamespace(text=text)])


class GeminiClientAdapter:
    """Injectable LLM client adapter wrapping `google.genai.Client`."""

    def __init__(
        self, api_key: str | None = None, genai_client: Any | None = None
    ) -> None:
        if genai_client is not None:
            client = genai_client
        else:
            from google import genai

            if not api_key:
                raise RuntimeError("GEMINI_API_KEY is not set in the environment.")
            client = genai.Client(api_key=api_key)
        self.messages = _GeminiMessagesProxy(client)


def _get_provider_and_model() -> tuple[str, str]:
    """Resolve the active LLM provider and model name from environment variables."""
    _load_env()
    provider = os.getenv("LLM_PROVIDER", DEFAULT_LLM_PROVIDER).strip().lower()
    if provider == "anthropic":
        return provider, os.getenv("LLM_MODEL", DEFAULT_LLM_MODEL)
    if provider == "gemini":
        return provider, os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)
    raise ValueError(
        f"Unsupported LLM_PROVIDER={provider!r}. Expected 'anthropic' or 'gemini'."
    )


def _get_default_client(provider: str | None = None) -> Any:
    """Instantiate the default LLM client for the configured provider."""
    _load_env()
    resolved_provider = (
        provider or os.getenv("LLM_PROVIDER", DEFAULT_LLM_PROVIDER)
    ).strip().lower()

    if resolved_provider == "anthropic":
        import anthropic

        api_key = os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            raise RuntimeError("ANTHROPIC_API_KEY is not set in the environment.")
        return anthropic.Anthropic(api_key=api_key)

    if resolved_provider == "gemini":
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is not set in the environment.")
        return GeminiClientAdapter(api_key=api_key)

    raise ValueError(
        f"Unsupported LLM_PROVIDER={resolved_provider!r}. Expected 'anthropic' or 'gemini'."
    )


def _cache_key(chunk_text: str, model: str) -> str:
    """Compute SHA-256 cache key over chunk text, model, and prompt version."""
    payload = f"{PROMPT_VERSION}\n{model}\n{chunk_text}".encode("utf-8")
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
        logger.warning("Ignoring corrupt proposer cache entry %s: %s", path, exc)
        return None


def _save_to_cache(cache_dir: Path, key: str, extraction: Extraction) -> None:
    """Persist validated Extraction to disk cache."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"{key}.json"
    path.write_text(extraction.model_dump_json(indent=2), encoding="utf-8")


def _call_llm(
    client: Any,
    model: str,
    user_prompt: str,
    system_prompt: str = SYSTEM_PROMPT,
) -> str:
    """Invoke Anthropic Messages API (or compatible fake) and return raw text."""
    response = client.messages.create(
        model=model,
        max_tokens=2000,
        temperature=0,
        system=system_prompt,
        messages=[{"role": "user", "content": user_prompt}],
    )
    raw_text = response.content[0].text
    logger.info("Raw LLM output (model=%s): %s", model, raw_text)
    return raw_text


def _parse_extraction(raw_text: str) -> Extraction:
    """Strip markdown fences, parse JSON, and validate against Extraction."""
    cleaned = _strip_markdown_fences(raw_text)
    parsed = json.loads(cleaned)
    return Extraction.model_validate(parsed)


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
) -> list[Claim]:
    """Propose atomic claims for `chunk_text` using the configured LLM.

    Retries ONCE if JSON parsing or Pydantic validation fails.
    Caches validated extractions on disk keyed by sha256(chunk_text + model + prompt_version).
    """
    provider, model = _get_provider_and_model()
    resolved_cache_dir = Path(
        cache_dir or os.getenv("PROPOSER_CACHE_DIR", DEFAULT_CACHE_DIR)
    )
    key = _cache_key(chunk_text, model)

    if use_cache:
        cached = _load_from_cache(resolved_cache_dir, key)
        if cached is not None:
            logger.debug("Proposer cache hit for key %s", key)
            return cached

    llm_client = client if client is not None else _get_default_client(provider)
    user_prompt = _build_user_prompt(chunk_text, doc_meta)

    raw_text = _call_llm(llm_client, model, user_prompt)
    try:
        extraction = _parse_extraction(raw_text)
    except (json.JSONDecodeError, ValidationError) as err:
        logger.warning("Proposer output validation failed (%s); retrying once.", err)
        retry_prompt = (
            f"{user_prompt}\n\n"
            f"Your previous output failed JSON/schema validation with error:\n{err}\n"
            f"Previous output:\n{raw_text}\n\n"
            "Fix the output and return ONLY valid JSON matching {\"claims\": [...]}."
        )
        raw_retry = _call_llm(llm_client, model, retry_prompt)
        extraction = _parse_extraction(raw_retry)

    if use_cache:
        _save_to_cache(resolved_cache_dir, key, extraction)

    return extraction.claims


def retry_with_feedback(
    chunk_text: str,
    claim: Claim,
    reason: str,
    doc_meta: dict[str, Any] | None = None,
    client: Any | None = None,
) -> Optional[Claim]:
    """Ask the LLM to correct a single claim that failed deterministic verification."""
    provider, model = _get_provider_and_model()
    llm_client = client if client is not None else _get_default_client(provider)

    prompt = (
        f"{_build_user_prompt(chunk_text, doc_meta)}\n\n"
        f"The following proposed claim failed verification with reason: {reason}\n"
        f"Failed claim JSON:\n{claim.model_dump_json()}\n\n"
        "Return ONLY valid JSON {\"claims\": [corrected_claim]} with an exact verbatim "
        "quote from the chunk, or {\"claims\": []} if the fact is not explicitly present."
    )
    raw_text = _call_llm(llm_client, model, prompt)
    try:
        extraction = _parse_extraction(raw_text)
        return extraction.claims[0] if extraction.claims else None
    except (json.JSONDecodeError, ValidationError) as err:
        logger.warning("retry_with_feedback failed validation: %s", err)
        return None
