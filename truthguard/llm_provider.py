"""Shared multi-provider LLM client with retries, circuit breakers, OpenRouter support, and safe JSON parsing."""

from __future__ import annotations

import logging
import os
import random
import re
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Optional, TypeVar

import httpx
from dotenv import load_dotenv
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

T = TypeVar("T")

SUPPORTED_PROVIDERS = ("gemini", "openrouter", "anthropic")

DEFAULT_LLM_PROVIDER = "anthropic"
DEFAULT_LLM_MODEL = "claude-haiku-5-5"
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
DEFAULT_OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_OPENROUTER_MODELS = (
    "nvidia/nemotron-3-ultra-550b-a55b:free,"
    "nvidia/nemotron-3.5-lightning:free"
)

PERMANENT_ERROR_STATUS_CODES = frozenset({400, 401, 403, 404})

DEFAULT_MAX_ATTEMPTS_PER_MODEL = 3
DEFAULT_BACKOFF_BASE_SECONDS = 2.0
DEFAULT_MAX_BACKOFF_SECONDS = 30.0
DEFAULT_REQUEST_TIMEOUT_SECONDS = 60.0
DEFAULT_CIRCUIT_BREAKER_SECONDS = 60.0

USER_FRIENDLY_BUSY_MESSAGE = "The AI provider is busy. Please try again in a minute."

_PLACEHOLDER_KEY_PREFIXES = (
    "sk-ant-your-key",
    "your-gemini-api-key",
    "your-openrouter-api-key",
    "your-",
    "changeme",
    "placeholder",
)

# Conservative secret scrubbing patterns for diagnostic messages (never log keys/prompts).
_SECRET_SCRUB_RE = re.compile(
    r"(?:Bearer\s+[A-Za-z0-9._\-]+|sk-[A-Za-z0-9_\-]{10,}|AIza[0-9A-Za-z_\-]{10,}|"
    r"sk-or-[A-Za-z0-9_\-]{10,}|[?&]key=[^&\s]+|(?:prompt|contents|messages)\s*=\s*\S+)",
    re.IGNORECASE,
)


def _safe_exception_summary(exc: Exception, status_code: Optional[int]) -> str:
    """Return a concise, secret-free diagnostic summary without raw provider payloads."""
    exc_name = type(exc).__name__
    if status_code is not None:
        return f"HTTP {status_code} ({exc_name})"
    if isinstance(exc, (httpx.TimeoutException, TimeoutError)):
        return f"Timeout ({exc_name})"
    if isinstance(exc, (httpx.ConnectError, httpx.TransportError, ConnectionError, OSError)):
        return f"Network error ({exc_name})"
    return sanitize_error_text(exc_name, max_len=120)


class ProviderUnavailable(RuntimeError):
    """Raised when every eligible LLM provider/model in the chain fails."""

    def __init__(
        self,
        message: str = USER_FRIENDLY_BUSY_MESSAGE,
        attempts: int = 0,
        failures: Optional[list[str]] = None,
    ) -> None:
        super().__init__(message)
        self.user_message = USER_FRIENDLY_BUSY_MESSAGE
        self.attempts = attempts
        self.failures = failures or []


class _NonRetryableProviderError(Exception):
    """Internal wrapper for fail-fast errors (HTTP 400, 401, 403, missing config)."""

    def __init__(self, status_code: Optional[int], reason: str) -> None:
        super().__init__(reason)
        self.status_code = status_code
        self.reason = reason


class MultiProviderClients:
    """Mapping of provider name -> injected client adapter for multi-provider tests."""

    def __init__(self, clients: dict[str, Any]) -> None:
        self.clients = {k.strip().lower(): v for k, v in clients.items()}


class LLMInfo(BaseModel):
    """Compact provider/model telemetry exposed on /ask, /synthesize, and /ingest responses."""

    provider: str
    model: str
    fallback_used: bool = False
    is_free_model: bool = False
    attempts: int = 0
    latency_ms: Optional[float] = None
    primary_provider: Optional[str] = None
    primary_model: Optional[str] = None


@dataclass(frozen=True)
class ModelCandidate:
    """Single ordered (provider, model) candidate in the fallback chain."""

    provider: str
    model: str
    is_primary: bool = False
    key_configured: bool = False
    is_free_model: bool = False
    skip_reason: Optional[str] = None


@dataclass
class LLMExecutionResult:
    """Internal result carrying parsed data, raw text, and call telemetry."""

    parsed: Any
    raw_text: str
    llm_info: LLMInfo
    network_attempts: int
    validation_attempts: int
    raw_had_think_tags: bool = False
    raw_had_fences: bool = False


@dataclass
class OpenRouterModelCheck:
    """Catalog verification snapshot for a configured OpenRouter model."""

    slug: str
    available: bool
    is_free: bool
    context_length: Optional[int] = None
    supports_structured_outputs: bool = False
    is_vision_model: bool = False
    reason: Optional[str] = None


@dataclass
class GeminiModelCheck:
    """Catalog verification snapshot for a configured Gemini model."""

    slug: str
    available: bool
    supports_generate_content: bool = True
    reason: Optional[str] = None


@dataclass
class _CircuitState:
    open_until: Optional[float] = None
    disabled: bool = False
    disabled_reason: Optional[str] = None
    last_error: Optional[str] = None
    last_success_at: Optional[datetime] = None
    consecutive_failures: int = 0


class _CircuitRegistry:
    """Thread-safe per-(provider, model) circuit breaker, disable state, and status store."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._states: dict[tuple[str, str], _CircuitState] = {}

    def clear(self) -> None:
        with self._lock:
            self._states.clear()

    def disable_permanently(
        self,
        provider: str,
        model: str,
        reason: str,
        error_summary: Optional[str] = None,
    ) -> None:
        key = (provider.lower(), model)
        safe_reason = sanitize_error_text(reason, max_len=160)
        safe_err = sanitize_error_text(error_summary or reason)
        with self._lock:
            st = self._states.setdefault(key, _CircuitState())
            st.disabled = True
            st.disabled_reason = safe_reason
            st.open_until = None
            st.last_error = safe_err
            st.consecutive_failures += 1

    def is_disabled(self, provider: str, model: str) -> tuple[bool, Optional[str]]:
        key = (provider.lower(), model)
        with self._lock:
            st = self._states.get(key)
            if st is None or not st.disabled:
                return False, None
            return True, st.disabled_reason

    def is_open(self, provider: str, model: str, clock: Callable[[], float]) -> tuple[bool, float]:
        key = (provider.lower(), model)
        now = clock()
        with self._lock:
            st = self._states.get(key)
            if st is None or st.disabled or st.open_until is None:
                return False, 0.0
            remaining = st.open_until - now
            if remaining <= 0:
                st.open_until = None
                return False, 0.0
            return True, round(remaining, 2)

    def record_success(
        self,
        provider: str,
        model: str,
        now_utc: Callable[[], datetime],
    ) -> None:
        key = (provider.lower(), model)
        ts = now_utc()
        with self._lock:
            st = self._states.setdefault(key, _CircuitState())
            st.open_until = None
            st.last_error = None
            st.last_success_at = ts
            st.consecutive_failures = 0

    def record_failure(
        self,
        provider: str,
        model: str,
        error_summary: str,
        *,
        open_circuit: bool,
        breaker_seconds: float,
        clock: Callable[[], float],
    ) -> None:
        key = (provider.lower(), model)
        now = clock()
        safe_err = sanitize_error_text(error_summary)
        with self._lock:
            st = self._states.setdefault(key, _CircuitState())
            st.last_error = safe_err
            st.consecutive_failures += 1
            if open_circuit and breaker_seconds > 0 and not st.disabled:
                st.open_until = now + breaker_seconds

    def snapshot(
        self, provider: str, model: str, clock: Callable[[], float]
    ) -> dict[str, Any]:
        key = (provider.lower(), model)
        now = clock()
        with self._lock:
            st = self._states.get(key)
            if st is None:
                return {
                    "disabled": False,
                    "disabled_reason": None,
                    "circuit_open": False,
                    "open_remaining_seconds": 0.0,
                    "last_error": None,
                    "last_success_at": None,
                }
            is_open = (not st.disabled) and st.open_until is not None and st.open_until > now
            remaining = max(0.0, round(st.open_until - now, 2)) if is_open and st.open_until else 0.0
            return {
                "disabled": st.disabled,
                "disabled_reason": st.disabled_reason,
                "circuit_open": is_open,
                "open_remaining_seconds": remaining,
                "last_error": st.last_error,
                "last_success_at": (
                    st.last_success_at.isoformat() if st.last_success_at else None
                ),
            }


CIRCUIT_REGISTRY = _CircuitRegistry()

_CATALOG_LOCK = threading.Lock()
_OPENROUTER_CATALOG_VERIFIED: bool = False
_OPENROUTER_CATALOG_MAP: dict[str, OpenRouterModelCheck] = {}
_OPENROUTER_LAST_CHECK_ERROR: Optional[str] = None
_OPENROUTER_SUGGESTED_REPLACEMENTS: list[str] = []

_GEMINI_CATALOG_VERIFIED: bool = False
_GEMINI_CATALOG_MAP: dict[str, GeminiModelCheck] = {}
_GEMINI_LAST_CHECK_ERROR: Optional[str] = None


def sanitize_error_text(text: str, max_len: int = 240) -> str:
    """Scrub credentials, Bearer tokens, and keys from error diagnostics."""
    cleaned = _SECRET_SCRUB_RE.sub("[REDACTED]", str(text or ""))
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned[:max_len]


def is_real_api_key(val: str | None) -> bool:
    """Return True if an env API key exists and is not a placeholder."""
    if not val:
        return False
    cleaned = val.strip()
    if len(cleaned) < 12:
        return False
    low = cleaned.lower()
    return not any(low.startswith(prefix) for prefix in _PLACEHOLDER_KEY_PREFIXES)


def _load_env() -> None:
    """Load environment variables from .env without overriding shell-set env vars."""
    if os.getenv("TRUTHGUARD_SKIP_DOTENV", "").strip().lower() in {"1", "true", "yes"}:
        return
    load_dotenv(override=False)
    pkg_env = Path(__file__).resolve().parent / ".env"
    if pkg_env.exists():
        load_dotenv(dotenv_path=pkg_env, override=False)


def _parse_bool(env_name: str, default: bool) -> bool:
    raw = os.getenv(env_name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() not in {"0", "false", "no", "off"}


def _parse_int(env_name: str, default: int, minimum: int = 1) -> int:
    raw = os.getenv(env_name)
    if raw is None or not raw.strip():
        return default
    try:
        return max(minimum, int(raw.strip()))
    except ValueError:
        return default


def _parse_float(env_name: str, default: float, minimum: float = 0.0) -> float:
    raw = os.getenv(env_name)
    if raw is None or not raw.strip():
        return default
    try:
        return max(minimum, float(raw.strip()))
    except ValueError:
        return default


@dataclass(frozen=True)
class LLMResilienceSettings:
    """Runtime settings for multi-provider fallback, retries, and circuit breakers."""

    provider_chain: tuple[str, ...]
    gemini_model: str
    gemini_fallback_model: Optional[str]
    openrouter_base_url: str
    openrouter_models: tuple[str, ...]
    anthropic_model: str
    max_attempts_per_model: int
    backoff_base_seconds: float
    request_timeout_seconds: float
    circuit_breaker_seconds: float
    allow_free_fallback: bool
    gemini_key_configured: bool
    openrouter_key_configured: bool
    anthropic_key_configured: bool


def resolve_provider_chain() -> list[str]:
    """Resolve ordered provider chain honoring backward-compatible configuration rules."""
    _load_env()
    chain_raw = os.getenv("LLM_PROVIDER_CHAIN", "").strip()
    primary_raw = os.getenv("LLM_PROVIDER", "").strip().lower()

    if primary_raw and primary_raw not in SUPPORTED_PROVIDERS and not chain_raw:
        raise ValueError(
            f"Unsupported LLM_PROVIDER={primary_raw!r}. "
            f"Expected one of {SUPPORTED_PROVIDERS}."
        )

    ordered: list[str] = []
    if chain_raw:
        for item in chain_raw.split(","):
            p = item.strip().lower()
            if not p:
                continue
            if p not in SUPPORTED_PROVIDERS:
                raise ValueError(
                    f"Unsupported provider {p!r} in LLM_PROVIDER_CHAIN. "
                    f"Expected one of {SUPPORTED_PROVIDERS}."
                )
            if p not in ordered:
                ordered.append(p)
    elif primary_raw:
        ordered.append(primary_raw)
        if primary_raw != "openrouter" and is_real_api_key(os.getenv("OPENROUTER_API_KEY")):
            ordered.append("openrouter")
    else:
        ordered.extend(["gemini", "openrouter"])

    if not ordered:
        ordered.extend(["gemini", "openrouter"])

    # Append Anthropic only when a real key exists and it is not already in the chain.
    if is_real_api_key(os.getenv("ANTHROPIC_API_KEY")) and "anthropic" not in ordered:
        ordered.append("anthropic")

    return ordered


def get_llm_settings(
    *,
    gemini_model_override: Optional[str] = None,
    anthropic_model_override: Optional[str] = None,
) -> LLMResilienceSettings:
    """Resolve current environment configuration into an immutable settings object."""
    _load_env()
    chain = tuple(resolve_provider_chain())
    gem_primary = (gemini_model_override or os.getenv("GEMINI_MODEL", "")).strip() or DEFAULT_GEMINI_MODEL
    gem_fallback = os.getenv("GEMINI_FALLBACK_MODEL", "").strip() or None
    if gem_fallback == gem_primary:
        gem_fallback = None

    or_base = (
        os.getenv("OPENROUTER_BASE_URL", DEFAULT_OPENROUTER_BASE_URL).strip().rstrip("/")
        or DEFAULT_OPENROUTER_BASE_URL
    )
    or_raw = os.getenv("OPENROUTER_MODELS", "").strip()
    if or_raw:
        or_models = tuple(
            dict.fromkeys(m.strip() for m in or_raw.split(",") if m.strip())
        )
    else:
        or_models = tuple(m.strip() for m in DEFAULT_OPENROUTER_MODELS.split(",") if m.strip())

    anth_model = (anthropic_model_override or os.getenv("LLM_MODEL", "")).strip() or DEFAULT_LLM_MODEL

    return LLMResilienceSettings(
        provider_chain=chain,
        gemini_model=gem_primary,
        gemini_fallback_model=gem_fallback,
        openrouter_base_url=or_base,
        openrouter_models=or_models,
        anthropic_model=anth_model,
        max_attempts_per_model=_parse_int(
            "LLM_MAX_ATTEMPTS_PER_MODEL", DEFAULT_MAX_ATTEMPTS_PER_MODEL, minimum=1
        ),
        backoff_base_seconds=_parse_float(
            "LLM_BACKOFF_BASE_SECONDS", DEFAULT_BACKOFF_BASE_SECONDS, minimum=0.0
        ),
        request_timeout_seconds=_parse_float(
            "LLM_REQUEST_TIMEOUT_SECONDS", DEFAULT_REQUEST_TIMEOUT_SECONDS, minimum=1.0
        ),
        circuit_breaker_seconds=_parse_float(
            "LLM_CIRCUIT_BREAKER_SECONDS", DEFAULT_CIRCUIT_BREAKER_SECONDS, minimum=0.0
        ),
        allow_free_fallback=_parse_bool("LLM_ALLOW_FREE_FALLBACK", True),
        gemini_key_configured=is_real_api_key(os.getenv("GEMINI_API_KEY")),
        openrouter_key_configured=is_real_api_key(os.getenv("OPENROUTER_API_KEY")),
        anthropic_key_configured=is_real_api_key(os.getenv("ANTHROPIC_API_KEY")),
    )


def is_image_input_openrouter_model(
    slug: str, catalog_item: Optional[dict[str, Any]] = None
) -> tuple[bool, Optional[str]]:
    """Return (True, reason) when an OpenRouter slug is a '-vl' or image-input model."""
    low = (slug or "").strip().lower()
    if "-vl" in low:
        return True, "Vision-language ('-vl') model skipped; text-only models required"
    if catalog_item is not None:
        arch = catalog_item.get("architecture") or {}
        in_mods = [str(x).strip().lower() for x in (arch.get("input_modalities") or [])]
        modality = str(arch.get("modality") or "").strip().lower()
        input_side = modality.split("->", 1)[0] if "->" in modality else modality
        if "image" in in_mods or "image" in input_side:
            return True, "Image-input model skipped; text-only models required"
    return False, None


def _is_model_free_by_catalog_or_slug(slug: str) -> bool:
    with _CATALOG_LOCK:
        snap = _OPENROUTER_CATALOG_MAP.get(slug)
        if snap is not None:
            return snap.is_free
    return slug.strip().lower().endswith(":free")


def build_model_candidates(
    settings: Optional[LLMResilienceSettings] = None,
    *,
    gemini_model_override: Optional[str] = None,
    anthropic_model_override: Optional[str] = None,
    require_configured_keys: bool = True,
) -> list[ModelCandidate]:
    """Expand provider chain into ordered ModelCandidate objects with eligibility checks."""
    cfg = settings or get_llm_settings(
        gemini_model_override=gemini_model_override,
        anthropic_model_override=anthropic_model_override,
    )
    candidates: list[ModelCandidate] = []
    first_seen = False

    with _CATALOG_LOCK:
        catalog_verified = _OPENROUTER_CATALOG_VERIFIED
        catalog_map = dict(_OPENROUTER_CATALOG_MAP)
        gem_verified = _GEMINI_CATALOG_VERIFIED
        gem_map = dict(_GEMINI_CATALOG_MAP)

    for prov in cfg.provider_chain:
        if prov == "gemini":
            key_ok = cfg.gemini_key_configured
            models = [cfg.gemini_model]
            if cfg.gemini_fallback_model:
                models.append(cfg.gemini_fallback_model)
            for idx, m in enumerate(models):
                skip_reason = None
                is_dis, dis_reason = CIRCUIT_REGISTRY.is_disabled("gemini", m)
                gem_cat = gem_map.get(m)
                if require_configured_keys and not key_ok:
                    skip_reason = "GEMINI_API_KEY not configured"
                elif is_dis:
                    skip_reason = dis_reason or "permanently disabled"
                elif gem_verified and (gem_cat is None or not gem_cat.available):
                    skip_reason = (gem_cat.reason if gem_cat else None) or "Model not in Gemini catalog"
                candidates.append(
                    ModelCandidate(
                        provider="gemini",
                        model=m,
                        is_primary=(not first_seen and idx == 0),
                        key_configured=key_ok,
                        is_free_model=False,
                        skip_reason=skip_reason,
                    )
                )
                first_seen = True

        elif prov == "openrouter":
            key_ok = cfg.openrouter_key_configured
            for m in cfg.openrouter_models:
                cat = catalog_map.get(m)
                is_free = cat.is_free if cat is not None else _is_model_free_by_catalog_or_slug(m)
                is_vl, vl_reason = is_image_input_openrouter_model(m, None)
                is_dis, dis_reason = CIRCUIT_REGISTRY.is_disabled("openrouter", m)
                skip_reason: Optional[str] = None
                if require_configured_keys and not key_ok:
                    skip_reason = "OPENROUTER_API_KEY not configured"
                elif is_dis:
                    skip_reason = dis_reason or "permanently disabled"
                elif is_vl:
                    skip_reason = vl_reason
                elif is_free and not cfg.allow_free_fallback:
                    skip_reason = "Free fallback disabled (LLM_ALLOW_FREE_FALLBACK=false)"
                elif catalog_verified:
                    if cat is None or not cat.available:
                        skip_reason = (cat.reason if cat else None) or "Model not in OpenRouter /models catalog"
                    elif m.lower().endswith(":free") and not cat.is_free:
                        skip_reason = "Configured ':free' slug does not have zero pricing"
                candidates.append(
                    ModelCandidate(
                        provider="openrouter",
                        model=m,
                        is_primary=(not first_seen and skip_reason is None),
                        key_configured=key_ok,
                        is_free_model=is_free,
                        skip_reason=skip_reason,
                    )
                )
                first_seen = True

        elif prov == "anthropic":
            key_ok = cfg.anthropic_key_configured
            is_dis, dis_reason = CIRCUIT_REGISTRY.is_disabled("anthropic", cfg.anthropic_model)
            skip_reason = None
            if require_configured_keys and not key_ok:
                skip_reason = "ANTHROPIC_API_KEY not configured"
            elif is_dis:
                skip_reason = dis_reason or "permanently disabled"
            candidates.append(
                ModelCandidate(
                    provider="anthropic",
                    model=cfg.anthropic_model,
                    is_primary=(not first_seen),
                    key_configured=key_ok,
                    is_free_model=False,
                    skip_reason=skip_reason,
                )
            )
            first_seen = True

    return candidates


def verify_gemini_models(
    settings: Optional[LLMResilienceSettings] = None,
    *,
    genai_client: Any | None = None,
    cache_result: bool = True,
) -> dict[str, Any]:
    """Verify configured Gemini models against Gemini models.list(), disabling missing ones."""
    cfg = settings or get_llm_settings()
    if "gemini" not in cfg.provider_chain and genai_client is None:
        return {"verified": False, "models": [], "error": "Gemini not in provider chain."}
    if not cfg.gemini_key_configured and genai_client is None:
        err = "GEMINI_API_KEY not configured"
        if cache_result:
            with _CATALOG_LOCK:
                global _GEMINI_LAST_CHECK_ERROR
                _GEMINI_LAST_CHECK_ERROR = err
        return {"verified": False, "models": [], "error": err}

    try:
        if genai_client is not None:
            client = genai_client
        else:
            from google import genai

            client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
        listed = list(client.models.list())
    except Exception as exc:
        safe_err = sanitize_error_text(str(exc))
        logger.warning("Gemini model catalog check failed (%s); marking Gemini unverified.", safe_err)
        if cache_result:
            with _CATALOG_LOCK:
                _GEMINI_LAST_CHECK_ERROR = safe_err
        return {"verified": False, "models": [], "error": safe_err}

    by_short_name: dict[str, Any] = {}
    for item in listed:
        raw_name = str(getattr(item, "name", "") or "").strip()
        if not raw_name:
            continue
        short = raw_name.removeprefix("models/").strip()
        by_short_name[short] = item
        by_short_name[raw_name] = item

    configured_gem = [cfg.gemini_model]
    if cfg.gemini_fallback_model:
        configured_gem.append(cfg.gemini_fallback_model)

    checks: dict[str, GeminiModelCheck] = {}
    for slug in configured_gem:
        lookup = slug.strip().removeprefix("models/")
        item = by_short_name.get(lookup) or by_short_name.get(slug.strip())
        if item is None:
            reason = "model not found in Gemini catalog"
            logger.warning("Configured Gemini model %r unavailable (%s); disabling it.", slug, reason)
            checks[slug] = GeminiModelCheck(
                slug=slug, available=False, supports_generate_content=False, reason=reason
            )
            CIRCUIT_REGISTRY.disable_permanently("gemini", slug, reason, f"Startup check: {reason}")
            continue

        actions = getattr(item, "supported_actions", None)
        supports_gen = True
        if actions is not None:
            supports_gen = "generateContent" in [str(a) for a in actions]
        if not supports_gen:
            reason = "Gemini model does not support generateContent"
            logger.warning("Configured Gemini model %r unusable (%s); disabling it.", slug, reason)
            checks[slug] = GeminiModelCheck(
                slug=slug, available=False, supports_generate_content=False, reason=reason
            )
            CIRCUIT_REGISTRY.disable_permanently("gemini", slug, reason, f"Startup check: {reason}")
            continue

        checks[slug] = GeminiModelCheck(slug=slug, available=True, supports_generate_content=True)

    if cache_result:
        with _CATALOG_LOCK:
            global _GEMINI_CATALOG_VERIFIED
            _GEMINI_CATALOG_VERIFIED = True
            _GEMINI_CATALOG_MAP.clear()
            _GEMINI_CATALOG_MAP.update(checks)
            _GEMINI_LAST_CHECK_ERROR = None

    return {
        "verified": True,
        "total_catalog_models": len(by_short_name),
        "configured_checks": [c.__dict__ for c in checks.values()],
    }


def verify_all_models_on_startup(
    settings: Optional[LLMResilienceSettings] = None,
    *,
    gemini_client: Any | None = None,
    openrouter_http_client: Optional[httpx.Client] = None,
) -> dict[str, Any]:
    """Run startup verification against all configured provider model catalogs."""
    cfg = settings or get_llm_settings()
    gem_res: dict[str, Any] = {"verified": False}
    or_res: dict[str, Any] = {"verified": False}
    if "gemini" in cfg.provider_chain:
        gem_res = verify_gemini_models(cfg, genai_client=gemini_client, cache_result=True)
    if "openrouter" in cfg.provider_chain and cfg.openrouter_models:
        or_res = verify_openrouter_models(cfg, http_client=openrouter_http_client, cache_result=True)
    return {"gemini": gem_res, "openrouter": or_res}


def verify_openrouter_models(
    settings: Optional[LLMResilienceSettings] = None,
    *,
    http_client: Optional[httpx.Client] = None,
    cache_result: bool = True,
) -> dict[str, Any]:
    """Fetch GET {OPENROUTER_BASE_URL}/models, verify configured models, and suggest free Nemotron replacements."""
    cfg = settings or get_llm_settings()
    base = cfg.openrouter_base_url.rstrip("/")
    url = f"{base}/models"

    if not cfg.openrouter_models:
        return {"verified": False, "models": [], "replacements": [], "error": "No OpenRouter models configured."}

    try:
        if http_client is not None:
            resp = http_client.get(url, timeout=min(cfg.request_timeout_seconds, 20.0))
        else:
            with httpx.Client(timeout=min(cfg.request_timeout_seconds, 20.0)) as client:
                resp = client.get(url)
        resp.raise_for_status()
        payload = resp.json()
        raw_models = payload.get("data", []) if isinstance(payload, dict) else []
    except Exception as exc:
        safe_err = sanitize_error_text(str(exc))
        logger.warning("OpenRouter model catalog check failed (%s); skipping catalog pruning.", safe_err)
        if cache_result:
            with _CATALOG_LOCK:
                global _OPENROUTER_LAST_CHECK_ERROR
                _OPENROUTER_LAST_CHECK_ERROR = safe_err
        return {"verified": False, "models": [], "replacements": [], "error": safe_err}

    by_id: dict[str, dict[str, Any]] = {}
    free_nemotrons: list[OpenRouterModelCheck] = []
    for item in raw_models:
        if not isinstance(item, dict) or not item.get("id"):
            continue
        mid = str(item["id"]).strip()
        by_id[mid] = item
        pricing = item.get("pricing") or {}
        try:
            prompt_zero = float(str(pricing.get("prompt", "1"))) == 0.0
            comp_zero = float(str(pricing.get("completion", "1"))) == 0.0
            is_free = prompt_zero and comp_zero
        except (TypeError, ValueError):
            is_free = False
        params = set(str(p).lower() for p in (item.get("supported_parameters") or []))
        has_struct = bool({"structured_outputs", "response_format"} & params)
        ctx = int(item["context_length"]) if item.get("context_length") else None
        is_vis, _ = is_image_input_openrouter_model(mid, item)
        if "nemotron" in mid.lower() and is_free and not is_vis:
            free_nemotrons.append(
                OpenRouterModelCheck(
                    slug=mid,
                    available=True,
                    is_free=True,
                    context_length=ctx,
                    supports_structured_outputs=has_struct,
                    is_vision_model=False,
                )
            )

    free_nemotrons.sort(
        key=lambda c: (
            not c.supports_structured_outputs,
            -(c.context_length or 0),
            c.slug,
        )
    )

    checks: dict[str, OpenRouterModelCheck] = {}
    replacements: list[str] = []
    for slug in cfg.openrouter_models:
        is_vis_slug, vis_slug_reason = is_image_input_openrouter_model(slug, None)
        if is_vis_slug:
            logger.warning("Skipping OpenRouter vision/image model %r (%s).", slug, vis_slug_reason)
            checks[slug] = OpenRouterModelCheck(
                slug=slug,
                available=False,
                is_free=slug.lower().endswith(":free"),
                is_vision_model=True,
                reason=vis_slug_reason,
            )
            CIRCUIT_REGISTRY.disable_permanently(
                "openrouter", slug, vis_slug_reason or "vision-language model skipped", vis_slug_reason
            )
            for cand in free_nemotrons:
                if cand.slug not in cfg.openrouter_models and cand.slug not in replacements:
                    replacements.append(cand.slug)
                    break
            continue

        item = by_id.get(slug)
        if item is None:
            reason = "Model slug not found in OpenRouter catalog"
            logger.warning("Configured OpenRouter model %r is unavailable in %s/models.", slug, base)
            checks[slug] = OpenRouterModelCheck(
                slug=slug,
                available=False,
                is_free=slug.lower().endswith(":free"),
                reason=reason,
            )
            CIRCUIT_REGISTRY.disable_permanently("openrouter", slug, reason, f"Startup check: {reason}")
            for cand in free_nemotrons:
                if cand.slug not in cfg.openrouter_models and cand.slug not in replacements:
                    replacements.append(cand.slug)
                    break
            continue

        is_vis_cat, vis_cat_reason = is_image_input_openrouter_model(slug, item)
        if is_vis_cat:
            logger.warning(
                "Skipping OpenRouter image-input model %r based on catalog architecture (%s).",
                slug,
                vis_cat_reason,
            )
            checks[slug] = OpenRouterModelCheck(
                slug=slug,
                available=False,
                is_free=slug.lower().endswith(":free"),
                is_vision_model=True,
                reason=vis_cat_reason,
            )
            CIRCUIT_REGISTRY.disable_permanently(
                "openrouter", slug, vis_cat_reason or "image-input model skipped", vis_cat_reason
            )
            for cand in free_nemotrons:
                if cand.slug not in cfg.openrouter_models and cand.slug not in replacements:
                    replacements.append(cand.slug)
                    break
            continue

        pricing = item.get("pricing") or {}
        try:
            is_free = (
                float(str(pricing.get("prompt", "1"))) == 0.0
                and float(str(pricing.get("completion", "1"))) == 0.0
            )
        except (TypeError, ValueError):
            is_free = False

        params = set(str(p).lower() for p in (item.get("supported_parameters") or []))
        has_struct = bool({"structured_outputs", "response_format"} & params)
        ctx = int(item["context_length"]) if item.get("context_length") else None

        reason = None
        if slug.lower().endswith(":free") and not is_free:
            reason = "Model pricing is non-free"
            logger.warning("OpenRouter model %r is NOT free according to /models pricing.", slug)
        elif not is_free and cfg.allow_free_fallback:
            logger.warning("OpenRouter model %r is paid (prompt=%s).", slug, pricing.get("prompt"))

        checks[slug] = OpenRouterModelCheck(
            slug=slug,
            available=True,
            is_free=is_free,
            context_length=ctx,
            supports_structured_outputs=has_struct,
            is_vision_model=False,
            reason=reason,
        )

    if cache_result:
        with _CATALOG_LOCK:
            global _OPENROUTER_CATALOG_VERIFIED
            _OPENROUTER_CATALOG_VERIFIED = True
            _OPENROUTER_CATALOG_MAP.clear()
            _OPENROUTER_CATALOG_MAP.update(checks)
            _OPENROUTER_LAST_CHECK_ERROR = None
            _OPENROUTER_SUGGESTED_REPLACEMENTS[:] = replacements

    return {
        "verified": True,
        "total_catalog_models": len(by_id),
        "configured_checks": [c.__dict__ for c in checks.values()],
        "available_free_nemotron": [c.__dict__ for c in free_nemotrons],
        "suggested_replacements": replacements,
    }


def reset_openrouter_catalog_cache() -> None:
    """Reset cached Gemini and OpenRouter catalog verification state (used in tests)."""
    with _CATALOG_LOCK:
        global _OPENROUTER_CATALOG_VERIFIED, _OPENROUTER_LAST_CHECK_ERROR
        global _GEMINI_CATALOG_VERIFIED, _GEMINI_LAST_CHECK_ERROR
        _OPENROUTER_CATALOG_VERIFIED = False
        _OPENROUTER_CATALOG_MAP.clear()
        _OPENROUTER_LAST_CHECK_ERROR = None
        _OPENROUTER_SUGGESTED_REPLACEMENTS.clear()
        _GEMINI_CATALOG_VERIFIED = False
        _GEMINI_CATALOG_MAP.clear()
        _GEMINI_LAST_CHECK_ERROR = None


reset_llm_verification_caches = reset_openrouter_catalog_cache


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
        timeout: Optional[float] = None,
    ) -> Any:
        from google.genai import types

        user_content = "\n".join(str(m.get("content", "")) for m in messages)
        cfg_kwargs: dict[str, Any] = {
            "system_instruction": system,
            "temperature": temperature,
            "max_output_tokens": max_tokens,
            "response_mime_type": "application/json",
        }
        if timeout is not None and hasattr(types, "HttpOptions"):
            try:
                cfg_kwargs["http_options"] = types.HttpOptions(timeout=int(max(1, timeout) * 1000))
            except Exception:
                pass
        config = types.GenerateContentConfig(**cfg_kwargs)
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
        self,
        api_key: str | None = None,
        genai_client: Any | None = None,
        timeout_seconds: Optional[float] = None,
    ) -> None:
        if genai_client is not None:
            client = genai_client
        else:
            from google import genai

            if not api_key:
                raise RuntimeError("GEMINI_API_KEY is not set in the environment.")
            if timeout_seconds is not None:
                try:
                    from google.genai import types

                    client = genai.Client(
                        api_key=api_key,
                        http_options=types.HttpOptions(timeout=int(max(1, timeout_seconds) * 1000)),
                    )
                except Exception:
                    client = genai.Client(api_key=api_key)
            else:
                client = genai.Client(api_key=api_key)
        self.messages = _GeminiMessagesProxy(client)


class _OpenRouterMessagesProxy:
    """Exposes Anthropic-compatible `.messages.create(...)` over OpenRouter Chat Completions."""

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str = DEFAULT_OPENROUTER_BASE_URL,
        timeout_seconds: float = DEFAULT_REQUEST_TIMEOUT_SECONDS,
        http_client: Optional[httpx.Client] = None,
    ) -> None:
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout_seconds
        self._http_client = http_client

    def create(
        self,
        *,
        model: str,
        max_tokens: int,
        temperature: float,
        system: str,
        messages: list[dict[str, Any]],
        timeout: Optional[float] = None,
    ) -> Any:
        url = f"{self._base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "http://localhost:3000",
            "X-Title": "TruthGuard",
        }
        or_messages: list[dict[str, str]] = []
        if system and system.strip():
            or_messages.append({"role": "system", "content": system})
        for m in messages:
            or_messages.append(
                {"role": str(m.get("role", "user")), "content": str(m.get("content", ""))}
            )

        # OpenRouter reasoning models share max_tokens between <think> and JSON output.
        effective_max = max(int(max_tokens), 3000) if "nemotron" in model.lower() else int(max_tokens)
        body = {
            "model": model,
            "messages": or_messages,
            "temperature": temperature,
            "max_tokens": effective_max,
        }
        req_timeout = timeout or self._timeout
        if self._http_client is not None:
            resp = self._http_client.post(url, headers=headers, json=body, timeout=req_timeout)
        else:
            with httpx.Client(timeout=req_timeout) as client:
                resp = client.post(url, headers=headers, json=body)

        resp.raise_for_status()
        data = resp.json()
        choices = data.get("choices") or []
        if not choices or not isinstance(choices[0], dict):
            raise RuntimeError("OpenRouter returned empty choices.")
        message = choices[0].get("message") or {}
        content = message.get("content")
        if content is None:
            content = ""
        text = str(content)
        if not text.strip():
            # Keep raw empty string so JSON parser / validation repair catches it cleanly
            text = ""
        return SimpleNamespace(content=[SimpleNamespace(text=text)])


class OpenRouterClientAdapter:
    """Injectable OpenRouter client exposing `.messages.create(...)`."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        *,
        base_url: str = DEFAULT_OPENROUTER_BASE_URL,
        timeout_seconds: float = DEFAULT_REQUEST_TIMEOUT_SECONDS,
        http_client: Optional[httpx.Client] = None,
    ) -> None:
        if not api_key and http_client is None:
            raise RuntimeError("OPENROUTER_API_KEY is not set in the environment.")
        self.messages = _OpenRouterMessagesProxy(
            api_key=api_key or "test-openrouter-key",
            base_url=base_url,
            timeout_seconds=timeout_seconds,
            http_client=http_client,
        )


def _build_provider_client(
    provider: str,
    settings: Optional[LLMResilienceSettings] = None,
    *,
    http_client: Optional[httpx.Client] = None,
) -> Any:
    """Instantiate the client for a single named provider."""
    _load_env()
    cfg = settings or get_llm_settings()
    resolved = provider.strip().lower()

    if resolved == "anthropic":
        import anthropic

        api_key = os.getenv("ANTHROPIC_API_KEY")
        if not is_real_api_key(api_key):
            raise RuntimeError("ANTHROPIC_API_KEY is not set in the environment.")
        return anthropic.Anthropic(api_key=api_key, timeout=cfg.request_timeout_seconds)

    if resolved == "gemini":
        api_key = os.getenv("GEMINI_API_KEY")
        if not is_real_api_key(api_key):
            raise RuntimeError("GEMINI_API_KEY is not set in the environment.")
        return GeminiClientAdapter(api_key=api_key, timeout_seconds=cfg.request_timeout_seconds)

    if resolved == "openrouter":
        api_key = os.getenv("OPENROUTER_API_KEY")
        if not is_real_api_key(api_key) and http_client is None:
            raise RuntimeError("OPENROUTER_API_KEY is not set in the environment.")
        return OpenRouterClientAdapter(
            api_key=api_key,
            base_url=cfg.openrouter_base_url,
            timeout_seconds=cfg.request_timeout_seconds,
            http_client=http_client,
        )

    raise ValueError(
        f"Unsupported LLM_PROVIDER={resolved!r}. Expected 'anthropic', 'gemini', or 'openrouter'."
    )


def strip_markdown_fences(raw: str) -> str:
    """Strip <think> reasoning blocks, markdown code fences, and extract JSON cleanly."""
    text = (raw or "").strip()
    if not text:
        return ""

    # 1. Remove paired <think>...</think> blocks cleanly.
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE).strip()
    # Handle orphan closing </think> when opening tag was omitted.
    if "</think>" in text.lower() and "<think>" not in text.lower():
        parts = re.split(r"</think>", text, maxsplit=1, flags=re.IGNORECASE)
        if len(parts) == 2:
            text = parts[1].strip()
    # Handle trailing unclosed <think> if valid JSON appears before it.
    think_start = re.search(r"<think>", text, flags=re.IGNORECASE)
    if think_start is not None:
        prefix = text[: think_start.start()].strip()
        text = prefix if prefix else text[think_start.end() :].strip()

    # 2. Extract fenced JSON block anywhere inside text, or strip wrapping fences.
    full_fence = re.match(
        r"^```(?:json)?\s*\n?(.*?)\n?```$", text, re.DOTALL | re.IGNORECASE
    )
    if full_fence:
        text = full_fence.group(1).strip()
    else:
        embedded_fence = re.search(
            r"```(?:json)?\s*\n(.*?)\n?```", text, re.DOTALL | re.IGNORECASE
        )
        if embedded_fence:
            candidate = embedded_fence.group(1).strip()
            if candidate.startswith("{") or candidate.startswith("["):
                text = candidate

    return text.strip()


def extract_json_text(raw: str) -> str:
    """Clean <think>/fences and slice outermost valid JSON object/array from surrounding prose."""
    cleaned = strip_markdown_fences(raw)
    if not cleaned:
        raise ValueError("LLM returned empty output.")

    if cleaned[0] in {"{", "["}:
        # Fast path if already clean JSON
        return cleaned

    start_obj = cleaned.find("{")
    start_arr = cleaned.find("[")
    if start_obj == -1 and start_arr == -1:
        return cleaned
    if start_obj == -1:
        start = start_arr
        open_ch, close_ch = "[", "]"
    elif start_arr == -1 or start_obj < start_arr:
        start = start_obj
        open_ch, close_ch = "{", "}"
    else:
        start = start_arr
        open_ch, close_ch = "[", "]"

    # String-aware brace matching so ordinary text with '}' inside JSON strings isn't truncated.
    depth = 0
    in_string = False
    escaped = False
    for idx in range(start, len(cleaned)):
        ch = cleaned[idx]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return cleaned[start : idx + 1].strip()

    last_close = cleaned.rfind(close_ch)
    if last_close > start:
        return cleaned[start : last_close + 1].strip()
    return cleaned[start:].strip()


def _extract_status_code_and_headers(exc: Exception) -> tuple[Optional[int], Any]:
    """Extract HTTP status code and headers across httpx, google-genai, anthropic, and custom test errors."""
    resp = getattr(exc, "response", None)
    status_code = getattr(resp, "status_code", None) if resp is not None else None
    headers = getattr(resp, "headers", None) if resp is not None else None

    if status_code is None:
        status_code = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    if headers is None:
        headers = getattr(exc, "headers", None)

    if not isinstance(status_code, int):
        msg = str(exc)
        m = re.search(r"\b(400|401|403|404|429|500|502|503|504)\b", msg)
        if m:
            status_code = int(m.group(1))
        else:
            low_msg = msg.lower()
            if "not found for api version" in low_msg or "is not found" in low_msg:
                status_code = 404
            else:
                status_code = None

    return status_code, headers


def _parse_retry_after_seconds(headers: Any, now_utc: Callable[[], datetime]) -> Optional[float]:
    """Parse HTTP Retry-After header (seconds or HTTP-date)."""
    if not headers:
        return None
    raw = None
    for k in ("retry-after", "Retry-After"):
        if isinstance(headers, dict) and k in headers:
            raw = headers[k]
            break
        if hasattr(headers, "get"):
            val = headers.get(k)
            if val is not None:
                raw = val
                break
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    try:
        return max(0.0, float(text))
    except ValueError:
        try:
            target = parsedate_to_datetime(text)
            if target.tzinfo is None:
                target = target.replace(tzinfo=timezone.utc)
            delta = (target - now_utc()).total_seconds()
            return max(0.0, delta)
        except Exception:
            return None


def _is_retryable_exception(exc: Exception, status_code: Optional[int]) -> bool:
    """Classify HTTP 400/401/403 as non-retryable and 429/5xx/network/timeouts as retryable."""
    if status_code in {400, 401, 403, 404}:
        return False
    if status_code in {429, 500, 502, 503, 504}:
        return True
    if isinstance(
        exc,
        (
            httpx.ConnectError,
            httpx.ConnectTimeout,
            httpx.ReadTimeout,
            httpx.WriteTimeout,
            httpx.PoolTimeout,
            httpx.RemoteProtocolError,
            httpx.TimeoutException,
            httpx.TransportError,
            TimeoutError,
            ConnectionError,
            OSError,
        ),
    ):
        return True
    low = str(exc).lower()
    retry_markers = (
        "unavailable",
        "resource_exhausted",
        "rate limit",
        "ratelimit",
        "timeout",
        "timed out",
        "connection reset",
        "connection refused",
        "high demand",
        "service unavailable",
        "temporarily unavailable",
        "try again later",
        "overloaded",
    )
    return any(tok in low for tok in retry_markers)


def _compute_backoff_delay(
    failed_attempt_index: int,
    base_seconds: float,
    headers: Any,
    *,
    now_utc: Callable[[], datetime],
    jitter_fn: Callable[[float, float], float],
) -> float:
    """Compute bounded delay respecting Retry-After, exponential backoff, and jitter."""
    retry_after = _parse_retry_after_seconds(headers, now_utc)
    if retry_after is not None:
        return min(DEFAULT_MAX_BACKOFF_SECONDS, max(0.0, retry_after))
    raw_delay = base_seconds * (2 ** max(0, failed_attempt_index))
    capped = min(DEFAULT_MAX_BACKOFF_SECONDS, max(0.0, raw_delay))
    if capped <= 0.0:
        return 0.0
    jittered = capped * jitter_fn(0.85, 1.15)
    return round(min(DEFAULT_MAX_BACKOFF_SECONDS, max(0.0, jittered)), 3)


def _invoke_with_transient_retries(
    *,
    provider: str,
    model: str,
    llm_client: Any,
    system_prompt: str,
    user_prompt: str,
    max_tokens: int,
    temperature: float,
    settings: LLMResilienceSettings,
    sleep_fn: Callable[[float], None],
    clock: Callable[[], float],
    now_utc: Callable[[], datetime],
    jitter_fn: Callable[[float, float], float],
) -> tuple[str, int]:
    """Call `.messages.create(...)` for one (provider, model) with bounded transient retries."""
    attempts = 0
    max_attempts = max(1, settings.max_attempts_per_model)
    last_err: Optional[Exception] = None

    for attempt_idx in range(max_attempts):
        attempts += 1
        try:
            call_kwargs: dict[str, Any] = {
                "model": model,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "system": system_prompt,
                "messages": [{"role": "user", "content": user_prompt}],
            }
            response = llm_client.messages.create(**call_kwargs)
            content_items = getattr(response, "content", None) or []
            raw_text = str(getattr(content_items[0], "text", "") or "") if content_items else ""
            CIRCUIT_REGISTRY.record_success(provider, model, now_utc)
            return raw_text, attempts
        except Exception as exc:
            last_err = exc
            status_code, headers = _extract_status_code_and_headers(exc)
            safe_msg = _safe_exception_summary(exc, status_code)

            if not _is_retryable_exception(exc, status_code):
                if status_code in PERMANENT_ERROR_STATUS_CODES:
                    perm_reason = f"permanent error: {status_code}"
                    logger.warning(
                        "Permanent LLM failure; disabling model for remainder of process "
                        "(provider=%s, model=%s, status=%s): %s",
                        provider,
                        model,
                        status_code,
                        safe_msg,
                    )
                    CIRCUIT_REGISTRY.disable_permanently(
                        provider,
                        model,
                        reason=perm_reason,
                        error_summary=safe_msg,
                    )
                else:
                    logger.warning(
                        "Non-retryable LLM error (provider=%s, model=%s, status=%s): %s",
                        provider,
                        model,
                        status_code,
                        safe_msg,
                    )
                    CIRCUIT_REGISTRY.record_failure(
                        provider,
                        model,
                        safe_msg,
                        open_circuit=False,
                        breaker_seconds=settings.circuit_breaker_seconds,
                        clock=clock,
                    )
                raise _NonRetryableProviderError(status_code, safe_msg) from exc

            logger.warning(
                "Transient LLM failure (provider=%s, model=%s, attempt=%d/%d, status=%s): %s",
                provider,
                model,
                attempt_idx + 1,
                max_attempts,
                status_code,
                safe_msg,
            )
            if attempt_idx + 1 < max_attempts:
                delay = _compute_backoff_delay(
                    attempt_idx,
                    settings.backoff_base_seconds,
                    headers,
                    now_utc=now_utc,
                    jitter_fn=jitter_fn,
                )
                if delay > 0:
                    sleep_fn(delay)

    safe_last = _safe_exception_summary(
        last_err or RuntimeError("TransientError"),
        _extract_status_code_and_headers(last_err)[0] if last_err else None,
    )
    CIRCUIT_REGISTRY.record_failure(
        provider,
        model,
        safe_last,
        open_circuit=True,
        breaker_seconds=settings.circuit_breaker_seconds,
        clock=clock,
    )
    assert last_err is not None
    raise last_err


def execute_llm_with_fallback(
    *,
    system_prompt: str,
    user_prompt: str,
    validate_fn: Callable[[str], T],
    repair_prompt_builder: Optional[Callable[[str, str, Exception], str]] = None,
    max_tokens: int = 2000,
    temperature: float = 0.0,
    client: Any | None = None,
    provider_clients: Optional[dict[str, Any]] = None,
    settings: Optional[LLMResilienceSettings] = None,
    gemini_model_override: Optional[str] = None,
    anthropic_model_override: Optional[str] = None,
    purpose: str = "llm_call",
    sleep_fn: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
    now_utc: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
    jitter_fn: Callable[[float, float], float] = random.uniform,
) -> LLMExecutionResult:
    """Execute one logical LLM call across ordered providers/models with retries, circuit breaker & 1 repair/model.

    When a single opaque `client` is passed directly (`provider_clients` absent and `client`
    is not a multi-provider runner), invokes that single client cleanly without fallback
    while still running `validate_fn` + 1 repair retry, preserving unit test behavior.
    """
    t_start = clock()
    cfg = settings or get_llm_settings(
        gemini_model_override=gemini_model_override,
        anthropic_model_override=anthropic_model_override,
    )

    if isinstance(client, MultiProviderClients):
        provider_clients = client.clients
        client = None

    if client is not None and provider_clients is None:
        prov_primary = cfg.provider_chain[0] if cfg.provider_chain else "gemini"
        model_primary = (
            cfg.gemini_model
            if prov_primary == "gemini"
            else (
                cfg.openrouter_models[0]
                if prov_primary == "openrouter" and cfg.openrouter_models
                else cfg.anthropic_model
            )
        )
        raw_text = _call_single_injected_client(
            client, model_primary, system_prompt, user_prompt, max_tokens, temperature
        )
        val_attempts = 1
        try:
            parsed = validate_fn(raw_text)
        except Exception as err:
            if repair_prompt_builder is None:
                raise
            val_attempts += 1
            repair_prompt = repair_prompt_builder(user_prompt, raw_text, err)
            raw_retry = _call_single_injected_client(
                client, model_primary, system_prompt, repair_prompt, max_tokens, temperature
            )
            parsed = validate_fn(raw_retry)
            raw_text = raw_retry
        latency = round((clock() - t_start) * 1000.0, 2)
        return LLMExecutionResult(
            parsed=parsed,
            raw_text=raw_text,
            llm_info=LLMInfo(
                provider=prov_primary,
                model=model_primary,
                fallback_used=False,
                attempts=val_attempts,
                latency_ms=latency,
                primary_provider=prov_primary,
                primary_model=model_primary,
            ),
            network_attempts=val_attempts,
            validation_attempts=val_attempts,
            raw_had_think_tags="<think" in raw_text.lower() or "</think>" in raw_text.lower(),
            raw_had_fences="```" in raw_text,
        )

    use_injected_map = provider_clients is not None
    candidates = build_model_candidates(
        cfg,
        gemini_model_override=gemini_model_override,
        anthropic_model_override=anthropic_model_override,
        require_configured_keys=not use_injected_map,
    )
    if use_injected_map:
        scoped_candidates = [
            c for c in candidates if c.provider in (provider_clients or {})
        ]
        eligible_candidates = [c for c in scoped_candidates if c.skip_reason is None]
    else:
        scoped_candidates = [c for c in candidates if c.key_configured]
        eligible_candidates = [c for c in scoped_candidates if c.skip_reason is None]

    # Identify logical primary as the first keyed/injected candidate in chain (even if skipped/disabled)
    primary_cand = scoped_candidates[0] if scoped_candidates else (
        eligible_candidates[0] if eligible_candidates else (candidates[0] if candidates else None)
    )
    primary_provider = primary_cand.provider if primary_cand else "gemini"
    primary_model = primary_cand.model if primary_cand else cfg.gemini_model

    total_network_attempts = 0
    total_validation_attempts = 0
    failure_reasons: list[str] = []

    for cand in candidates:
        is_dis, dis_reason = CIRCUIT_REGISTRY.is_disabled(cand.provider, cand.model)
        if is_dis:
            logger.info(
                "Skipping %s/%s (%s): %s.",
                cand.provider,
                cand.model,
                purpose,
                dis_reason or "disabled",
            )
            failure_reasons.append(
                f"{cand.provider}/{cand.model}: disabled ({dis_reason or 'permanent error'})"
            )
            continue

        if cand.skip_reason is not None:
            failure_reasons.append(f"{cand.provider}/{cand.model}: {cand.skip_reason}")
            continue

        is_open, remaining = CIRCUIT_REGISTRY.is_open(cand.provider, cand.model, clock)
        if is_open:
            logger.info(
                "Skipping %s/%s (%s): circuit breaker open for %.1fs.",
                cand.provider,
                cand.model,
                purpose,
                remaining,
            )
            failure_reasons.append(
                f"{cand.provider}/{cand.model}: circuit open ({remaining:.1f}s remaining)"
            )
            continue

        try:
            if use_injected_map:
                if cand.provider not in (provider_clients or {}):
                    failure_reasons.append(f"{cand.provider}/{cand.model}: no injected client")
                    continue
                llm_client = (provider_clients or {})[cand.provider]
            else:
                llm_client = _build_provider_client(cand.provider, settings=cfg)
        except Exception as exc:
            safe_err = sanitize_error_text(str(exc))
            logger.warning(
                "Could not initialize client for %s/%s: %s",
                cand.provider,
                cand.model,
                safe_err,
            )
            failure_reasons.append(f"{cand.provider}/{cand.model}: {safe_err}")
            continue

        try:
            raw_text, net_attempts = _invoke_with_transient_retries(
                provider=cand.provider,
                model=cand.model,
                llm_client=llm_client,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                settings=cfg,
                sleep_fn=sleep_fn,
                clock=clock,
                now_utc=now_utc,
                jitter_fn=jitter_fn,
            )
            total_network_attempts += net_attempts
        except _NonRetryableProviderError as nr_err:
            total_network_attempts += 1
            failure_reasons.append(f"{cand.provider}/{cand.model}: {nr_err.reason}")
            continue
        except Exception as exc:
            # Exhausted transient retries -> circuit already opened by _invoke_with_transient_retries
            total_network_attempts += max(1, cfg.max_attempts_per_model)
            failure_reasons.append(f"{cand.provider}/{cand.model}: {sanitize_error_text(str(exc))}")
            continue

        # Validate output (+ optional max 1 repair attempt for THIS model only)
        total_validation_attempts += 1
        try:
            parsed = validate_fn(raw_text)
        except Exception as val_err:
            logger.warning(
                "LLM output validation failed (%s, provider=%s, model=%s): %s",
                purpose,
                cand.provider,
                cand.model,
                sanitize_error_text(str(val_err)),
            )
            if repair_prompt_builder is None:
                failure_reasons.append(
                    f"{cand.provider}/{cand.model}: validation failed ({sanitize_error_text(str(val_err))})"
                )
                continue
            repair_prompt = repair_prompt_builder(user_prompt, raw_text, val_err)
            try:
                raw_retry, repair_net = _invoke_with_transient_retries(
                    provider=cand.provider,
                    model=cand.model,
                    llm_client=llm_client,
                    system_prompt=system_prompt,
                    user_prompt=repair_prompt,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    settings=cfg,
                    sleep_fn=sleep_fn,
                    clock=clock,
                    now_utc=now_utc,
                    jitter_fn=jitter_fn,
                )
                total_network_attempts += repair_net
                total_validation_attempts += 1
                parsed = validate_fn(raw_retry)
                raw_text = raw_retry
            except _NonRetryableProviderError as nr_err:
                total_network_attempts += 1
                failure_reasons.append(f"{cand.provider}/{cand.model}: {nr_err.reason}")
                continue
            except Exception as retry_err:
                logger.warning(
                    "Validation repair failed for %s/%s: %s; trying next model.",
                    cand.provider,
                    cand.model,
                    sanitize_error_text(str(retry_err)),
                )
                failure_reasons.append(
                    f"{cand.provider}/{cand.model}: repair validation failed"
                )
                continue

        fallback_used = (cand.provider != primary_provider) or (cand.model != primary_model)
        latency_ms = round((clock() - t_start) * 1000.0, 2)
        info = LLMInfo(
            provider=cand.provider,
            model=cand.model,
            fallback_used=fallback_used,
            is_free_model=cand.is_free_model,
            attempts=total_network_attempts,
            latency_ms=latency_ms,
            primary_provider=primary_provider,
            primary_model=primary_model,
        )
        logger.info(
            "LLM success (%s): provider=%s model=%s fallback_used=%s attempts=%d latency_ms=%.1f",
            purpose,
            info.provider,
            info.model,
            info.fallback_used,
            info.attempts,
            latency_ms,
        )
        return LLMExecutionResult(
            parsed=parsed,
            raw_text=raw_text,
            llm_info=info,
            network_attempts=total_network_attempts,
            validation_attempts=total_validation_attempts,
            raw_had_think_tags="<think" in raw_text.lower() or "</think>" in raw_text.lower(),
            raw_had_fences="```" in raw_text,
        )

    logger.error(
        "All LLM providers failed (%s, attempts=%d): %s",
        purpose,
        total_network_attempts,
        "; ".join(failure_reasons),
    )
    raise ProviderUnavailable(
        USER_FRIENDLY_BUSY_MESSAGE,
        attempts=total_network_attempts,
        failures=failure_reasons,
    )


def _call_single_injected_client(
    client: Any,
    model: str,
    system_prompt: str,
    user_prompt: str,
    max_tokens: int,
    temperature: float,
) -> str:
    response = client.messages.create(
        model=model,
        max_tokens=max_tokens,
        temperature=temperature,
        system=system_prompt,
        messages=[{"role": "user", "content": user_prompt}],
    )
    return str(response.content[0].text)


def get_llm_status(clock: Callable[[], float] = time.monotonic) -> dict[str, Any]:
    """Return safe, secret-free configuration, catalog verification, and disabled/circuit status."""
    cfg = get_llm_settings()
    candidates = build_model_candidates(cfg, require_configured_keys=True)
    with _CATALOG_LOCK:
        catalog_verified = _OPENROUTER_CATALOG_VERIFIED
        catalog_err = _OPENROUTER_LAST_CHECK_ERROR
        catalog_map = dict(_OPENROUTER_CATALOG_MAP)
        suggested = list(_OPENROUTER_SUGGESTED_REPLACEMENTS)
        gem_verified = _GEMINI_CATALOG_VERIFIED
        gem_err = _GEMINI_LAST_CHECK_ERROR
        gem_map = dict(_GEMINI_CATALOG_MAP)

    models_out: list[dict[str, Any]] = []
    for cand in candidates:
        snap = CIRCUIT_REGISTRY.snapshot(cand.provider, cand.model, clock)
        or_cat = catalog_map.get(cand.model) if cand.provider == "openrouter" else None
        gem_cat = gem_map.get(cand.model) if cand.provider == "gemini" else None

        disabled = bool(snap["disabled"])
        disabled_reason = snap["disabled_reason"]

        if cand.provider == "gemini":
            is_verified = bool(gem_verified and gem_cat and gem_cat.available)
            cat_available = gem_cat.available if gem_cat else None
            cat_is_free: Optional[bool] = None
        elif cand.provider == "openrouter":
            is_verified = bool(
                catalog_verified
                and or_cat
                and or_cat.available
                and not or_cat.is_vision_model
            )
            cat_available = or_cat.available if or_cat else None
            cat_is_free = or_cat.is_free if or_cat else None
        else:
            is_verified = False
            cat_available = None
            cat_is_free = None

        if disabled:
            reason_txt = disabled_reason or "permanent error"
            status_str = (
                reason_txt if reason_txt.startswith("disabled") else f"disabled ({reason_txt})"
            )
            eligible = False
        elif cand.skip_reason is not None:
            low_skip = cand.skip_reason.lower()
            is_model_invalid = any(
                k in low_skip
                for k in ("not found", "vision", "image-input", "-vl", "catalog", "non-free", "generatecontent")
            )
            if is_model_invalid:
                disabled = True
                disabled_reason = disabled_reason or cand.skip_reason
                status_str = f"disabled ({cand.skip_reason})"
            else:
                status_str = f"Skipped ({cand.skip_reason})"
            eligible = False
        elif snap["circuit_open"]:
            status_str = f"Circuit open ({snap['open_remaining_seconds']}s)"
            eligible = False
        elif is_verified:
            status_str = "Ready"
            eligible = True
        else:
            status_str = "unverified"
            eligible = True

        models_out.append(
            {
                "provider": cand.provider,
                "model": cand.model,
                "is_primary": cand.is_primary,
                "key_configured": cand.key_configured,
                "is_free_model": cand.is_free_model,
                "eligible": eligible,
                "verified": is_verified,
                "disabled": disabled,
                "disabled_reason": disabled_reason,
                "status": status_str,
                "skip_reason": cand.skip_reason,
                "circuit_open": snap["circuit_open"],
                "open_remaining_seconds": snap["open_remaining_seconds"],
                "last_error": snap["last_error"],
                "last_success_at": snap["last_success_at"],
                "catalog_available": cat_available,
                "catalog_is_free": cat_is_free,
            }
        )

    return {
        "provider_chain": list(cfg.provider_chain),
        "allow_free_fallback": cfg.allow_free_fallback,
        "circuit_breaker_seconds": cfg.circuit_breaker_seconds,
        "max_attempts_per_model": cfg.max_attempts_per_model,
        "gemini_catalog_verified": gem_verified,
        "gemini_catalog_error": gem_err,
        "openrouter_catalog_verified": catalog_verified,
        "openrouter_catalog_error": catalog_err,
        "openrouter_suggested_replacements": suggested,
        "models": models_out,
    }
