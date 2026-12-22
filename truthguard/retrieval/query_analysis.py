"""Query normalization, as-of/scope parsing, and deterministic ledger key mapping."""

from __future__ import annotations

import json
import logging
import os
import re
from datetime import date
from typing import Any, Optional

from pydantic import BaseModel, Field
from rapidfuzz import fuzz
from sqlalchemy import select
from sqlalchemy.orm import Session

from truthguard.ingestion.proposer import (
    _get_default_client,
    _get_provider_and_model,
    _load_env,
    _strip_markdown_fences,
)
from truthguard.llm_provider import execute_llm_with_fallback, extract_json_text
from truthguard.ledger.embeddings import embed
from truthguard.ledger.models import Claim

logger = logging.getLogger(__name__)

DEFAULT_KEY_MIN_SIMILARITY = 0.76
DEFAULT_KEY_MERGE_MIN = 0.85

_KEY_STOPWORDS = {
    "a",
    "about",
    "an",
    "and",
    "any",
    "are",
    "as",
    "at",
    "be",
    "been",
    "by",
    "can",
    "company",
    "could",
    "day",
    "days",
    "did",
    "do",
    "does",
    "each",
    "employee",
    "employees",
    "for",
    "from",
    "get",
    "give",
    "given",
    "had",
    "has",
    "have",
    "how",
    "i",
    "in",
    "is",
    "it",
    "long",
    "many",
    "may",
    "mention",
    "might",
    "much",
    "my",
    "of",
    "on",
    "or",
    "per",
    "policy",
    "rule",
    "rules",
    "say",
    "should",
    "staff",
    "state",
    "tell",
    "that",
    "the",
    "this",
    "to",
    "was",
    "were",
    "what",
    "when",
    "where",
    "which",
    "who",
    "will",
    "with",
    "would",
    "year",
    "years",
}

# In-memory cache of embedded "subject attribute" strings keyed by (subject, attribute)
_KEY_EMBEDDING_CACHE: dict[tuple[str, str], list[float]] = {}

_GENERIC_ATTR_STOPWORDS = {
    "entitlement",
    "allocation",
    "allowance",
    "limit",
    "rate",
    "period",
    "requirement",
    "policy",
    "rule",
    "rules",
    "amount",
    "threshold",
    "duration",
    "max",
    "paid",
}

_TOPIC_NOISE_WORDS = _GENERIC_ATTR_STOPWORDS | {
    "employee",
    "staff",
    "worker",
    "person",
    "member",
    "all",
    "full",
    "time",
    "general",
    "on",
    "of",
    "for",
    "in",
    "to",
    "and",
    "or",
    "with",
    "the",
    "a",
    "an",
}

_EXCLUSIVE_ROLE_TOKENS = {
    "contractor",
    "consultant",
    "probation",
    "director",
    "intern",
    "ug",
    "pg",
    "undergraduate",
    "postgraduate",
}

_AUDIENCE_MODIFIERS = {
    "female",
    "male",
    "eligible",
    "regular",
    "permanent",
}

_ATTR_STOPWORD_SUFFIXES = {
    "entitlement",
    "allocation",
    "policy",
    "rule",
    "rules",
    "requirement",
    "day",
    "days",
    "limit",
    "max",
    "maximum",
    "period",
    "duration",
}

_STRUCTURAL_META_PREDICATE_PREFIXES = (
    "supersedes_",
    "modifies_",
    "amends_",
    "replaces_",
    "cancels_",
    "withdraws_",
    "revokes_",
    "repeals_",
)

_STRUCTURAL_META_PREDICATES = {
    "supersedes_clause",
    "supersedes_document",
    "modifies_document",
    "amends_document",
    "replaces_document",
}

_META_QUERY_RE = re.compile(
    r"\b(?:supersed\w*|modif\w*|amend\w*|replac\w*|cancel\w*|withdraw\w*|revok\w*|repeal\w*|clause)\b",
    re.IGNORECASE,
)

_CADENCE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "recurring_year",
        re.compile(
            r"\b(?:per|each|every|a|for)\s+(?:calendar\s+|fiscal\s+|financial\s+)?year\b"
            r"|\bcalendar\s+year(?:\s+\d{4})?\b"
            r"|\bannually\b"
            r"|\bp\.?\s*a\.?\b",
            re.IGNORECASE,
        ),
    ),
    (
        "annual",
        re.compile(
            r"\b(?:per|each|every|a|for)\s+(?:calendar\s+|fiscal\s+|financial\s+)?year\b"
            r"|\bcalendar\s+year(?:\s+\d{4})?\b"
            r"|\bannual(?:ly)?\b"
            r"|\bp\.?\s*a\.?\b",
            re.IGNORECASE,
        ),
    ),
    (
        "monthly",
        re.compile(
            r"\b(?:per|each|every|a)\s+(?:completed\s+|calendar\s+)?month\b|\bmonthly\b",
            re.IGNORECASE,
        ),
    ),
    (
        "weekly",
        re.compile(
            r"\b(?:per|each|every|a)\s+(?:work(?:ing)?\s+)?week\b|\bweekly\b",
            re.IGNORECASE,
        ),
    ),
    (
        "daily",
        re.compile(
            r"\b(?:per|each|every|a)\s+(?:work(?:ing)?\s+|business\s+)?day\b|\bdaily\b",
            re.IGNORECASE,
        ),
    ),
)


def singularize_token(tok: str) -> str:
    """Normalize regular English plural nouns/tokens to singular form."""
    t = tok.strip().lower()
    if len(t) <= 3:
        return t
    if t.endswith("ies") and len(t) > 4:
        return t[:-3] + "y"
    if t.endswith(("sses", "ches", "shes", "xes", "zes")) and len(t) > 5:
        return t[:-2]
    if t.endswith("s") and not t.endswith(("ss", "us", "is", "as", "os")):
        return t[:-1]
    return t


def is_structural_meta_predicate(predicate: str) -> bool:
    """Return True for structural document/clause-graph pointer predicates."""
    low = (predicate or "").strip().lower()
    return low in _STRUCTURAL_META_PREDICATES or low.startswith(
        _STRUCTURAL_META_PREDICATE_PREFIXES
    )


def query_asks_meta_relation(question: str) -> bool:
    """Return True when the question explicitly asks about document/clause supersession."""
    return bool(_META_QUERY_RE.search(question or ""))


def extract_cadence_buckets(text: str) -> set[str]:
    """Detect normalized temporal recurrence buckets (e.g. 'per year' <-> 'per calendar year')."""
    if not text:
        return set()
    return {name for name, pat in _CADENCE_PATTERNS if pat.search(text)}


def cadence_overlap_score(query: str, target_text: str) -> int:
    """Return count of shared normalized recurrence cadence buckets between query and target."""
    q_cad = extract_cadence_buckets(query)
    if not q_cad:
        return 0
    return len(q_cad & extract_cadence_buckets(target_text))


def _norm_words(text: str) -> tuple[str, ...]:
    return tuple(
        singularize_token(w)
        for w in re.findall(r"[a-z0-9]+", (text or "").lower())
        if w
    )


def canonical_attr_tokens(attr: str) -> set[str]:
    """Return meaningful non-filler tokens of a ledger attribute/predicate."""
    parts = [singularize_token(p) for p in re.split(r"[_\s]+", (attr or "").lower()) if p]
    core = {p for p in parts if p not in _GENERIC_ATTR_STOPWORDS}
    return core if core else set(parts)


def canonical_attr_match(a1: str, a2: str) -> bool:
    """Return True when two predicates represent the same underlying attribute family."""
    n1 = (a1 or "").strip().lower()
    n2 = (a2 or "").strip().lower()
    if n1 == n2:
        return True
    if is_structural_meta_predicate(n1) or is_structural_meta_predicate(n2):
        return False
    c1 = canonical_attr_tokens(n1)
    c2 = canonical_attr_tokens(n2)
    return bool(c1 and c2 and (c1 == c2 or c1 <= c2 or c2 <= c1))


def canonical_subject_match(s1: str, s2: str) -> bool:
    """Return True when two ledger subjects agree modulo plurals and qualifiers."""
    t1 = _norm_words(s1)
    t2 = _norm_words(s2)
    if t1 == t2:
        return True
    set1 = {w for w in t1 if len(w) > 1}
    set2 = {w for w in t2 if len(w) > 1}
    if not set1 or not set2:
        return False
    if (set1 & _EXCLUSIVE_ROLE_TOKENS) != (set2 & _EXCLUSIVE_ROLE_TOKENS):
        return False
    return set1 <= set2 or set2 <= set1


def canonical_topic_tokens(subject: str, attribute: str) -> set[str]:
    """Extract combined core topic tokens across (subject, attribute), stripping noise."""
    raw = list(_norm_words(subject)) + list(_norm_words(attribute))
    core = {w for w in raw if len(w) > 1 and w not in _TOPIC_NOISE_WORDS}
    return core if core else {w for w in raw if len(w) > 1}


def keys_are_canonical_siblings(
    k1: tuple[str, str], k2: tuple[str, str]
) -> bool:
    """Return True when two (subject, attribute) ledger keys refer to the same topic."""
    s1, a1 = (k1[0] or "").strip(), (k1[1] or "").strip()
    s2, a2 = (k2[0] or "").strip(), (k2[1] or "").strip()
    if (s1.lower(), a1.lower()) == (s2.lower(), a2.lower()):
        return True
    if is_structural_meta_predicate(a1) or is_structural_meta_predicate(a2):
        return False

    c1 = canonical_topic_tokens(s1, a1)
    c2 = canonical_topic_tokens(s2, a2)
    if (c1 & _EXCLUSIVE_ROLE_TOKENS) != (c2 & _EXCLUSIVE_ROLE_TOKENS):
        return False

    if canonical_subject_match(s1, s2) and canonical_attr_match(a1, a2):
        return True

    if len(c1) >= 2 and len(c2) >= 2:
        if c1 == c2:
            return True
        if c1 < c2 or c2 < c1:
            sup_subj = set(_norm_words(s2)) if c1 < c2 else set(_norm_words(s1))
            extra = (c2 - c1) if c1 < c2 else (c1 - c2)
            if extra <= _AUDIENCE_MODIFIERS and extra <= sup_subj:
                return True
    return False


def expand_canonical_keys(
    requested_keys: list[tuple[str, str]],
    ledger_keys: list[tuple[str, str]],
) -> list[tuple[str, str]]:
    """Expand requested (subject, attribute) keys to all canonical sibling keys in the ledger."""
    if not requested_keys:
        return []
    expanded: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for rk in requested_keys:
        norm_rk = (rk[0].strip(), rk[1].strip())
        key_l = (norm_rk[0].lower(), norm_rk[1].lower())
        if key_l not in seen:
            seen.add(key_l)
            expanded.append(norm_rk)
        for lk in ledger_keys:
            lk_l = (lk[0].strip().lower(), lk[1].strip().lower())
            if lk_l in seen:
                continue
            if keys_are_canonical_siblings(norm_rk, lk):
                seen.add(lk_l)
                expanded.append(lk)
    return expanded


def canonicalize_key_against_ledger(
    subject: str,
    predicate: str,
    existing_keys: list[tuple[str, str]] | set[tuple[str, str]],
) -> tuple[str, str]:
    """Reuse an existing canonical ledger (subject, predicate) when a new claim matches its topic."""
    clean_sub = re.sub(r"\s+", " ", (subject or "").strip())
    clean_pred = re.sub(r"\s+", "_", (predicate or "").strip().lower())
    cand = (clean_sub, clean_pred)
    if is_structural_meta_predicate(clean_pred):
        return cand

    matches: list[tuple[str, str]] = []
    for ex_sub, ex_pred in existing_keys:
        if (ex_sub.strip().lower(), ex_pred.strip().lower()) == (
            clean_sub.lower(),
            clean_pred.lower(),
        ):
            return (ex_sub, ex_pred)
        if keys_are_canonical_siblings(cand, (ex_sub, ex_pred)):
            matches.append((ex_sub, ex_pred))

    if not matches:
        return cand
    matches.sort(key=lambda pair: (len(pair[1]), len(pair[0]), pair[0].lower(), pair[1].lower()))
    return matches[0]


def normalize_unit(unit: Optional[str]) -> str:
    """Normalize value units (e.g. 'days'->'day', 'weeks'->'week') for compatibility checks."""
    if not unit:
        return ""
    cleaned = re.sub(r"\s+", " ", str(unit).strip().lower())
    if not cleaned:
        return ""
    parts = [singularize_token(p) if p.isalpha() else p for p in re.split(r"([/\s-]+)", cleaned) if p]
    return "".join(parts).strip()


def normalize_attribute(raw_attr: str) -> str:
    """Normalize an attribute name: lowercase, snake_case, light stemming, strip stopword suffixes."""
    cleaned = re.sub(r"[^a-z0-9]+", "_", (raw_attr or "").strip().lower()).strip("_")
    if not cleaned:
        return ""
    if is_structural_meta_predicate(cleaned):
        return cleaned
    tokens = [singularize_token(t) for t in cleaned.split("_") if t]
    kept = [t for t in tokens if t not in _ATTR_STOPWORD_SUFFIXES]
    final_tokens = kept if kept else tokens
    return "_".join(final_tokens)


def normalize_subject(subject: str) -> str:
    """Normalize a subject phrase: lowercase, collapse whitespace, light singularization of trailing words."""
    raw = re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", (subject or "").lower())
    out: list[str] = []
    for tok in raw:
        if "-" in tok:
            parts = tok.split("-")
            parts[-1] = singularize_token(parts[-1])
            out.append("-".join(parts))
        else:
            out.append(singularize_token(tok))
    return " ".join(out)


_PAIR_EMBED_CACHE: dict[str, list[float]] = {}


def _cached_embed_single(text: str) -> list[float]:
    if text not in _PAIR_EMBED_CACHE:
        _PAIR_EMBED_CACHE[text] = embed([text])[0]
    return _PAIR_EMBED_CACHE[text]


def _units_are_incompatible(u1: Optional[str] | set[str], u2: Optional[str] | set[str]) -> bool:
    s1 = {normalize_unit(x) for x in (u1 if isinstance(u1, (set, tuple, list)) else [u1]) if normalize_unit(x)}
    s2 = {normalize_unit(x) for x in (u2 if isinstance(u2, (set, tuple, list)) else [u2]) if normalize_unit(x)}
    if not s1 or not s2:
        return False
    return s1.isdisjoint(s2)


def key_merge_similarity(
    k1: tuple[str, str],
    k2: tuple[str, str],
    *,
    unit1: Optional[str] | set[str] = None,
    unit2: Optional[str] | set[str] = None,
) -> tuple[float, dict[str, Any]]:
    """Compute similarity in [0, 1] between two (subject, attribute) keys for canonical key merging.

    Combines normalized attribute strings, rapidfuzz token similarity, and local bge-small embeddings.
    Enforces unit equality (days != weeks), structural meta predicate isolation, and exclusive role parity.
    """
    s1, a1 = (k1[0] or "").strip(), (k1[1] or "").strip()
    s2, a2 = (k2[0] or "").strip(), (k2[1] or "").strip()
    if _units_are_incompatible(unit1, unit2):
        return 0.0, {"veto": "unit_mismatch"}

    if is_structural_meta_predicate(a1) or is_structural_meta_predicate(a2):
        if (s1.lower(), a1.lower()) == (s2.lower(), a2.lower()):
            return 1.0, {"exact_meta": True}
        return 0.0, {"veto": "structural_meta_predicate"}

    ns1, ns2 = normalize_subject(s1), normalize_subject(s2)
    na1, na2 = normalize_attribute(a1), normalize_attribute(a2)

    r1 = set(ns1.split()) & _EXCLUSIVE_ROLE_TOKENS
    r2 = set(ns2.split()) & _EXCLUSIVE_ROLE_TOKENS
    if r1 != r2:
        return 0.0, {"veto": f"role_mismatch:{sorted(r1)}!={sorted(r2)}"}

    if ns1 == ns2 and na1 == na2:
        return 1.0, {"norm_attr_1": na1, "norm_attr_2": na2, "exact_normalized": True}

    a1_str, a2_str = na1.replace("_", " "), na2.replace("_", " ")
    f1_str, f2_str = f"{ns1} {a1_str}".strip(), f"{ns2} {a2_str}".strip()

    cos_f = _dot(_cached_embed_single(f1_str), _cached_embed_single(f2_str))
    cos_a = _dot(_cached_embed_single(a1_str), _cached_embed_single(a2_str))
    rf_f = fuzz.token_sort_ratio(f1_str, f2_str) / 100.0
    rf_a = fuzz.token_sort_ratio(a1_str, a2_str) / 100.0

    score_f = 0.55 * cos_f + 0.45 * rf_f
    score_a = 0.55 * cos_a + 0.45 * rf_a
    raw_avg = 0.5 * score_f + 0.5 * score_a

    final = raw_avg
    if keys_are_canonical_siblings((s1, a1), (s2, a2)) and min(cos_f, score_a) >= 0.50:
        final = max(raw_avg, 0.90)

    return round(min(1.0, max(0.0, final)), 4), {
        "norm_subj_1": ns1,
        "norm_subj_2": ns2,
        "norm_attr_1": na1,
        "norm_attr_2": na2,
        "cos_full": round(cos_f, 4),
        "rf_full": round(rf_f, 4),
        "cos_attr": round(cos_a, 4),
        "rf_attr": round(rf_a, 4),
        "raw_avg": round(raw_avg, 4),
    }


def resolve_canonical_key(
    subject: str,
    raw_attribute: str,
    unit: Optional[str],
    existing_registry: dict[tuple[str, str], set[str]] | list[tuple[str, str, Optional[str]]],
    *,
    key_merge_min: Optional[float] = None,
) -> tuple[str, str, Optional[float]]:
    """Resolve (subject, raw_attribute) against existing canonical registry using KEY_MERGE_MIN.

    Returns (canonical_subject, canonical_attribute, merge_similarity_if_merged).
    Never merges keys whose non-empty normalized units differ.
    """
    clean_subj = re.sub(r"\s+", " ", (subject or "").strip())
    norm_attr = normalize_attribute(raw_attribute)
    if not norm_attr:
        norm_attr = re.sub(r"\s+", "_", (raw_attribute or "").strip().lower())

    if is_structural_meta_predicate(norm_attr):
        return clean_subj, norm_attr, None

    if isinstance(existing_registry, dict):
        items = list(existing_registry.items())
    else:
        tmp: dict[tuple[str, str], set[str]] = {}
        for ex_s, ex_a, ex_u in existing_registry:
            u_norm = normalize_unit(ex_u)
            bucket = tmp.setdefault((ex_s, ex_a), set())
            if u_norm:
                bucket.add(u_norm)
        items = list(tmp.items())

    # Exact lowercase match first (respecting unit compatibility!)
    nu = normalize_unit(unit)
    for (ex_s, ex_a), ex_units in items:
        if ex_s.strip().lower() == clean_subj.lower() and ex_a.strip().lower() == norm_attr.lower():
            if not _units_are_incompatible(nu, ex_units):
                return ex_s, ex_a, 1.0

    threshold = key_merge_min if key_merge_min is not None else get_key_merge_min()
    best_pair: Optional[tuple[str, str]] = None
    best_score = 0.0
    for (ex_s, ex_a), ex_units in items:
        score, _ = key_merge_similarity(
            (clean_subj, norm_attr),
            (ex_s, ex_a),
            unit1=nu,
            unit2=ex_units,
        )
        if score >= threshold and score > best_score:
            best_score = score
            best_pair = (ex_s, ex_a)

    if best_pair is not None:
        return best_pair[0], best_pair[1], best_score

    return clean_subj, norm_attr, None


def canonicalize_key_against_ledger(
    subject: str,
    predicate: str,
    existing_keys: list[tuple[str, str]] | set[tuple[str, str]],
) -> tuple[str, str]:
    """Compatibility helper mapping (subject, predicate) to an existing canonical key without unit info."""
    entries = [(s, p, None) for s, p in existing_keys]
    sub, pred, _ = resolve_canonical_key(subject, predicate, None, entries)
    return sub, pred


def get_key_min_similarity() -> float:
    """Return calibrated KEY_MIN_SIMILARITY threshold from environment."""
    _load_env()
    raw = os.getenv("KEY_MIN_SIMILARITY")
    if raw is None or not raw.strip():
        return DEFAULT_KEY_MIN_SIMILARITY
    try:
        return float(raw.strip())
    except ValueError:
        logger.warning("Invalid KEY_MIN_SIMILARITY=%r; using default %.2f", raw, DEFAULT_KEY_MIN_SIMILARITY)
        return DEFAULT_KEY_MIN_SIMILARITY


def get_key_merge_min() -> float:
    """Return calibrated KEY_MERGE_MIN threshold from environment."""
    _load_env()
    raw = os.getenv("KEY_MERGE_MIN")
    if raw is None or not raw.strip():
        return DEFAULT_KEY_MERGE_MIN
    try:
        return float(raw.strip())
    except ValueError:
        logger.warning("Invalid KEY_MERGE_MIN=%r; using default %.2f", raw, DEFAULT_KEY_MERGE_MIN)
        return DEFAULT_KEY_MERGE_MIN


class LedgerKey(BaseModel):
    """A candidate (subject, attribute) key present in the Truth Ledger."""

    subject: str
    attribute: str
    score: float = 0.0
    source: str = "embedding"


class QueryPlan(BaseModel):
    """Structured query plan derived from the user's question and context."""

    original_question: str
    normalized_question: str
    as_of: date
    asker_scope: Optional[str] = None
    candidate_keys: list[LedgerKey] = Field(default_factory=list)


def normalize_question(question: str) -> str:
    """Trim, collapse whitespace, and expand common abbreviations in a user question."""
    cleaned = re.sub(r"\s+", " ", question.strip())
    return re.sub(r"\bwfh\b", "work from home", cleaned, flags=re.IGNORECASE)


def parse_as_of_date(as_of: Optional[date | str]) -> date:
    """Parse an optional ISO date string or date object; default to today."""
    if as_of is None or as_of == "":
        return date.today()
    if isinstance(as_of, date):
        return as_of
    return date.fromisoformat(str(as_of).strip())


def extract_content_tokens(text: str) -> list[str]:
    """Extract normalized non-stopword content tokens, preserving order without duplicates."""
    raw_tokens = re.findall(r"[a-zA-Z0-9%-]+", text.lower().replace("_", " "))
    seen: set[str] = set()
    out: list[str] = []
    for raw in raw_tokens:
        tok = raw.strip("-")
        if not tok or tok in _KEY_STOPWORDS or len(tok) <= 1:
            continue
        norm = singularize_token(tok)
        if norm in _KEY_STOPWORDS or norm in seen:
            continue
        seen.add(norm)
        out.append(norm)
    return out


def _strip_stopwords(text: str) -> str:
    """Remove common question stopwords to sharpen lexical fuzzy comparison."""
    filtered = extract_content_tokens(text)
    return " ".join(filtered) if filtered else text.lower()


def _dot(a: list[float], b: list[float]) -> float:
    """Compute dot product (cosine similarity for L2-normalized vectors)."""
    return sum(x * y for x, y in zip(a, b))


def _ensure_key_embeddings(keys: list[tuple[str, str]]) -> None:
    """Embed any uncached (subject, attribute) ledger keys in a single batch."""
    missing = [k for k in keys if k not in _KEY_EMBEDDING_CACHE]
    if not missing:
        return
    texts = [f"{subj} {attr.replace('_', ' ')}" for subj, attr in missing]
    vectors = embed(texts)
    for key, vec in zip(missing, vectors):
        _KEY_EMBEDDING_CACHE[key] = vec


def filter_valid_ledger_keys(
    proposed: list[tuple[str, str]],
    ledger_keys: list[tuple[str, str]],
) -> list[tuple[str, str]]:
    """Verify proposed (subject, attribute) keys exist in the ledger (LLM proposes, code verifies)."""
    canonical_map = {
        (s.strip().lower(), a.strip().lower()): (s, a) for s, a in ledger_keys
    }
    accepted: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for subj, attr in proposed:
        norm_pair = (subj.strip().lower(), attr.strip().lower())
        if norm_pair in canonical_map:
            real_key = canonical_map[norm_pair]
            if real_key not in seen:
                seen.add(real_key)
                accepted.append(real_key)
        else:
            logger.info("Rejected non-existent proposed ledger key: (%r, %r)", subj, attr)
    return accepted


def _parse_key_mapping_json(raw_text: str) -> dict[str, Any]:
    cleaned = extract_json_text(raw_text)
    parsed = json.loads(cleaned)
    if not isinstance(parsed, dict) or not isinstance(parsed.get("keys"), list):
        raise ValueError("Expected JSON object with 'keys' list.")
    return parsed


def _propose_keys_with_llm(
    question: str,
    ledger_keys: list[tuple[str, str]],
    client: Any | None = None,
) -> list[tuple[str, str]]:
    """Optionally ask the shared LLM provider chain to select matching ledger keys."""
    if not ledger_keys:
        return []

    keys_str = "\n".join(f"- subject={s!r}, attribute={a!r}" for s, a in ledger_keys)
    system = (
        "You map user questions to existing Truth Ledger keys. "
        'Output ONLY JSON: {"keys": [{"subject": "...", "attribute": "..."}]}.'
    )
    user_prompt = (
        f"Question: {question}\n\n"
        f"Available ledger keys:\n{keys_str}\n\n"
        "Return up to 3 relevant keys from the list above."
    )
    try:
        exec_res = execute_llm_with_fallback(
            system_prompt=system,
            user_prompt=user_prompt,
            validate_fn=_parse_key_mapping_json,
            repair_prompt_builder=None,
            max_tokens=400,
            temperature=0.0,
            client=client,
            purpose="key_mapping",
        )
        data = exec_res.parsed
        raw_pairs = [
            (str(item.get("subject", "")), str(item.get("attribute", "")))
            for item in data.get("keys", [])
            if isinstance(item, dict)
        ]
    except Exception as exc:
        logger.warning("Failed to propose/parse LLM key mapping: %s", exc)
        return []
    return filter_valid_ledger_keys(raw_pairs, ledger_keys)


def map_question_to_keys(
    session: Session,
    normalized_question: str,
    top_n: int = 12,
    min_score: Optional[float] = None,
    use_llm_key_mapping: Optional[bool] = None,
    llm_client: Any | None = None,
) -> list[LedgerKey]:
    """Map a normalized question to distinct (subject, attribute) ledger keys.

    Uses embedding cosine similarity + rapidfuzz token matching + meaningful term overlap
    without an LLM by default. Broad queries that achieve 100% non-stopword coverage across
    multiple non-meta ledger keys preserve all covered topic keys cleanly.
    """
    rows = session.execute(select(Claim.subject, Claim.predicate).distinct()).all()
    ledger_keys: list[tuple[str, str]] = [(str(r[0]), str(r[1])) for r in rows]
    if not ledger_keys:
        return []

    effective_min_score = (
        min_score if min_score is not None else get_key_min_similarity()
    )
    _ensure_key_embeddings(ledger_keys)
    q_vec = embed([normalized_question])[0]
    q_tokens = extract_content_tokens(normalized_question)
    q_token_set = set(q_tokens)
    q_clean = " ".join(q_tokens) if q_tokens else normalized_question.lower()
    asks_meta = query_asks_meta_relation(normalized_question)
    q_cadence = extract_cadence_buckets(normalized_question)

    scored: list[LedgerKey] = []
    full_cov_keys: set[tuple[str, str]] = set()
    for subj, attr in ledger_keys:
        if not asks_meta and is_structural_meta_predicate(attr):
            continue

        k_vec = _KEY_EMBEDDING_CACHE[(subj, attr)]
        cos_sim = _dot(q_vec, k_vec)
        key_text = f"{subj} {attr.replace('_', ' ')}".lower()
        k_tokens = extract_content_tokens(key_text)
        k_clean = " ".join(k_tokens) if k_tokens else key_text
        shared_terms = q_token_set & set(k_tokens)
        token_sim = fuzz.token_set_ratio(q_clean, k_clean) / 100.0
        combined = round(0.68 * cos_sim + 0.32 * token_sim, 4)

        # A key match must never be accepted on similarity alone without a shared meaningful term.
        if not shared_terms:
            continue

        full_coverage = bool(q_token_set) and q_token_set <= set(k_tokens)
        strong_lexical = (
            token_sim >= 0.78 and len(shared_terms) >= 2 and cos_sim >= 0.65
        )
        if full_coverage and cos_sim >= 0.42:
            full_cov_keys.add((subj, attr))
            if q_cadence and (q_cadence & extract_cadence_buckets(key_text)):
                combined = round(min(1.0, combined + 0.03), 4)
        else:
            if cos_sim < effective_min_score and not strong_lexical:
                continue

            # Low-similarity matches near the threshold require rapidfuzz or multi-term keyword support.
            if cos_sim < max(effective_min_score + 0.02, 0.78):
                if token_sim < 0.65 and len(shared_terms) < 2:
                    continue

        scored.append(
            LedgerKey(
                subject=subj,
                attribute=attr,
                score=combined,
                source="embedding+fuzzy",
            )
        )

    scored.sort(key=lambda k: (-k.score, k.subject, k.attribute))
    if scored and scored[0].score >= 0.75:
        cutoff = max(0.56, scored[0].score - 0.15)
        scored = [
            k
            for k in scored
            if k.score >= cutoff or (k.subject, k.attribute) in full_cov_keys
        ]
    effective_cap = max(top_n, len(full_cov_keys), 15) if full_cov_keys else top_n
    selected = scored[:effective_cap]

    _load_env()
    llm_flag = (
        use_llm_key_mapping
        if use_llm_key_mapping is not None
        else os.getenv("USE_LLM_KEY_MAPPING", "false").strip().lower() == "true"
    )
    if llm_flag:
        verified_llm_keys = _propose_keys_with_llm(
            normalized_question, ledger_keys, client=llm_client
        )
        selected_pairs = {(k.subject, k.attribute) for k in selected}
        for subj, attr in verified_llm_keys:
            if (subj, attr) not in selected_pairs:
                selected.append(
                    LedgerKey(
                        subject=subj,
                        attribute=attr,
                        score=0.75,
                        source="llm_verified",
                    )
                )
                selected_pairs.add((subj, attr))

    return selected


def build_query_plan(
    session: Session,
    question: str,
    as_of: Optional[date | str] = None,
    asker_scope: Optional[str] = None,
    use_llm_key_mapping: Optional[bool] = None,
    llm_client: Any | None = None,
) -> QueryPlan:
    """Analyze a question into a normalized QueryPlan with date, scope, and ledger keys."""
    norm_q = normalize_question(question)
    if not norm_q:
        raise ValueError("Question must not be empty.")
    parsed_date = parse_as_of_date(as_of)
    clean_scope = asker_scope.strip() if asker_scope and asker_scope.strip() else None

    keys = map_question_to_keys(
        session,
        norm_q,
        use_llm_key_mapping=use_llm_key_mapping,
        llm_client=llm_client,
    )
    return QueryPlan(
        original_question=question,
        normalized_question=norm_q,
        as_of=parsed_date,
        asker_scope=clean_scope,
        candidate_keys=keys,
    )
