"""Configuration and LLM helpers for TruthGuard Step 4 Red-Team Critic."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Any, Literal

from truthguard.ingestion.proposer import (
    DEFAULT_GEMINI_MODEL,
    DEFAULT_LLM_MODEL,
    _get_default_client,
    _load_env,
)
from truthguard.llm_provider import get_llm_settings, is_real_api_key

logger = logging.getLogger(__name__)

# Default local NLI cross-encoder model and calibrated thresholds (overridden by env).
DEFAULT_NLI_MODEL = "cross-encoder/nli-deberta-v3-small"
DEFAULT_NLI_ENTAIL_MIN = 0.65
DEFAULT_NLI_CONTRA_MIN = 0.50
DEFAULT_CRITIC_MAX_LLM_CALLS_PER_RUN = 3
DEFAULT_CRITIC_COUNTER_QUERY_MAX = 8
DEFAULT_NLI_CACHE_DIR = ".cache/critic_nli"

# Baseline deterministic counter-query terms kept in one place (Part C Check 1).
BASELINE_COUNTER_TERMS: tuple[str, ...] = (
    "except",
    "excluding",
    "exception",
    "amended",
    "amendment",
    "replaces",
    "replaced",
    "supersedes",
    "superseded",
    "revised",
    "withdrawn",
    "unless",
    "notwithstanding",
    "with effect from",
    "save for",
    "other than",
)

# Synthetic / placeholder API key patterns treated as unconfigured.
_PLACEHOLDER_KEY_PREFIXES = (
    "sk-ant-your-key",
    "your-gemini-api-key",
    "your-",
    "changeme",
    "placeholder",
)


def _is_real_key(val: str | None) -> bool:
    """Return True if an API key env var appears populated with a non-placeholder value."""
    return is_real_api_key(val)


def has_configured_llm_key() -> bool:
    """Return True if ANY provider in the configured chain has a real API key (never logs keys)."""
    _load_env()
    try:
        cfg = get_llm_settings()
    except Exception:
        return False
    if "gemini" in cfg.provider_chain and cfg.gemini_key_configured:
        return True
    if "openrouter" in cfg.provider_chain and cfg.openrouter_key_configured:
        return True
    if "anthropic" in cfg.provider_chain and cfg.anthropic_key_configured:
        return True
    return False


@dataclass(frozen=True)
class CriticSettings:
    """Runtime settings resolved from environment variables."""

    llm_mode: Literal["hybrid", "off"]
    max_llm_calls_per_run: int
    counter_query_max: int
    nli_model: str
    nli_entail_min: float
    nli_contra_min: float
    nli_cache_dir: str


def _parse_int(env_name: str, default: int, minimum: int = 0) -> int:
    raw = os.getenv(env_name)
    if raw is None or not raw.strip():
        return default
    try:
        return max(minimum, int(raw.strip()))
    except ValueError:
        logger.warning("Invalid %s=%r; using default %d", env_name, raw, default)
        return default


def _parse_float(env_name: str, default: float) -> float:
    raw = os.getenv(env_name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw.strip())
    except ValueError:
        logger.warning("Invalid %s=%r; using default %.3f", env_name, raw, default)
        return default


def get_critic_settings() -> CriticSettings:
    """Load Critic configuration from environment variables cleanly."""
    _load_env()
    raw_mode = os.getenv("CRITIC_LLM_MODE", "").strip().lower()
    if raw_mode in {"hybrid", "off"}:
        llm_mode: Literal["hybrid", "off"] = raw_mode  # type: ignore[assignment]
    else:
        llm_mode = "hybrid" if has_configured_llm_key() else "off"

    return CriticSettings(
        llm_mode=llm_mode,
        max_llm_calls_per_run=_parse_int(
            "CRITIC_MAX_LLM_CALLS_PER_RUN",
            DEFAULT_CRITIC_MAX_LLM_CALLS_PER_RUN,
            minimum=0,
        ),
        counter_query_max=_parse_int(
            "CRITIC_COUNTER_QUERY_MAX",
            DEFAULT_CRITIC_COUNTER_QUERY_MAX,
            minimum=1,
        ),
        nli_model=os.getenv("NLI_MODEL", DEFAULT_NLI_MODEL).strip() or DEFAULT_NLI_MODEL,
        nli_entail_min=_parse_float("NLI_ENTAIL_MIN", DEFAULT_NLI_ENTAIL_MIN),
        nli_contra_min=_parse_float("NLI_CONTRA_MIN", DEFAULT_NLI_CONTRA_MIN),
        nli_cache_dir=os.getenv("CRITIC_NLI_CACHE_DIR", DEFAULT_NLI_CACHE_DIR).strip()
        or DEFAULT_NLI_CACHE_DIR,
    )


def get_critic_provider_and_model() -> tuple[str, str]:
    """Return cheapest configured primary provider & model reusing existing provider config."""
    _load_env()
    cfg = get_llm_settings()
    provider = cfg.provider_chain[0] if cfg.provider_chain else "gemini"
    if provider == "gemini":
        model = os.getenv("CRITIC_MODEL") or os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
        return provider, model or DEFAULT_GEMINI_MODEL
    if provider == "openrouter":
        model = os.getenv("CRITIC_MODEL") or (cfg.openrouter_models[0] if cfg.openrouter_models else "")
        return provider, model
    if provider == "anthropic":
        model = os.getenv("CRITIC_MODEL") or os.getenv("LLM_MODEL", DEFAULT_LLM_MODEL)
        return provider, model
    raise ValueError(f"Unsupported LLM_PROVIDER={provider!r}. Expected 'anthropic', 'gemini', or 'openrouter'.")


def get_critic_llm_client(provider: str | None = None) -> Any:
    """Reuse proposer's LLM client factory so there is only one provider abstraction."""
    resolved_provider, _ = (
        (provider.strip().lower(), "")
        if provider
        else get_critic_provider_and_model()
    )
    return _get_default_client(resolved_provider)
