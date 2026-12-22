"""Check 3: Deterministic Numeric, Currency, Unit, and Date consistency check."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from datetime import date
from typing import Optional

import dateparser

from truthguard.critic.checks.citation_check import CitedSourceRecord
from truthguard.critic.schemas import Finding
from truthguard.synthesis.schemas import AnswerClaim, DraftAnswer

logger = logging.getLogger(__name__)

# Word numbers one..one hundred
_ONES: dict[str, int] = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
}

_TENS: dict[str, int] = {
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}

_NUM_WORD_RE = re.compile(
    r"\b(?:one\s+hundred(?:\s+(?:and\s+)?(?:twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)(?:[-\s]+(?:one|two|three|four|five|six|seven|eight|nine))?|(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen))?|"
    r"(?:twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)(?:[-\s]+(?:one|two|three|four|five|six|seven|eight|nine))?|"
    r"nineteen|eighteen|seventeen|sixteen|fifteen|fourteen|thirteen|twelve|eleven|ten|nine|eight|seven|six|five|four|three|two|one)\b",
    re.IGNORECASE,
)

# Dates: ISO (2024-05-01), Month D YYYY, D Month YYYY, slash dates (15/04/2024)
_ISO_DATE_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
_MONTH_NAMES = (
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
)
_MONTH_DATE_RE = re.compile(
    rf"\b(?:{_MONTH_NAMES}\s+\d{{1,2}}(?:st|nd|rd|th)?,?\s+\d{{4}}|\d{{1,2}}(?:st|nd|rd|th)?\s+{_MONTH_NAMES},?\s+\d{{4}})\b",
    re.IGNORECASE,
)
_SLASH_DATE_RE = re.compile(r"\b\d{1,2}/\d{1,2}/\d{2,4}\b")

# Clock times (10:00, 15:00) so we preserve them cleanly without polluting plain numbers with "0"
_TIME_RE = re.compile(r"\b\d{1,2}:\d{2}\b")

# Numeric tokens (digits with optional commas and decimals)
_DIGIT_NUM_RE = re.compile(r"(?<![A-Za-z0-9.])\d+(?:,\d{3})*(?:\.\d+)?%?(?![A-Za-z0-9.])")

# Unit canonicalization map
_UNIT_ALIASES: dict[str, str] = {
    "%": "%",
    "percent": "%",
    "percentage": "%",
    "rs": "inr",
    "rs.": "inr",
    "inr": "inr",
    "₹": "inr",
    "rupee": "inr",
    "rupees": "inr",
    "day": "day",
    "days": "day",
    "week": "week",
    "weeks": "week",
    "month": "month",
    "months": "month",
    "year": "year",
    "years": "year",
    "calendar year": "year",
    "hour": "hour",
    "hours": "hour",
    "hr": "hour",
    "hrs": "hour",
    "minute": "minute",
    "minutes": "minute",
    "min": "minute",
    "mins": "minute",
    "character": "character",
    "characters": "character",
    "char": "character",
    "chars": "character",
    "days per week": "days_per_week",
    "days/week": "days_per_week",
    "day per week": "days_per_week",
    "day/week": "days_per_week",
    "ist": "ist",
}

_UNIT_PHRASE_RE = re.compile(
    r"(?:₹|\bRs\.?(?:\b|(?=\d))|\bINR\b|\brupees?\b|%|\bpercent(?:age)?\b|"
    r"\bcalendar\s+years?\b|\bdays?\s*(?:per|/)\s*week\b|"
    r"\b(?:days?|weeks?|months?|years?|hours?|hrs?|minutes?|mins?|characters?|chars?)\b)",
    re.IGNORECASE,
)


def normalize_unit(unit: Optional[str]) -> Optional[str]:
    """Normalize a currency, time, percentage, or character-count unit string."""
    if unit is None:
        return None
    cleaned = re.sub(r"\s+", " ", unit.strip().lower())
    if not cleaned:
        return None
    if cleaned in _UNIT_ALIASES:
        return _UNIT_ALIASES[cleaned]
    if cleaned.rstrip(".") in _UNIT_ALIASES:
        return _UNIT_ALIASES[cleaned.rstrip(".")]
    return cleaned


def _word_to_number(phrase: str) -> Optional[int]:
    """Convert an English number phrase ('twenty four', 'one hundred') into an integer."""
    tokens = [t for t in re.split(r"[\s-]+", phrase.strip().lower()) if t and t != "and"]
    if not tokens:
        return None
    if tokens == ["one", "hundred"]:
        return 100
    if len(tokens) == 1:
        tok = tokens[0]
        if tok in _ONES:
            return _ONES[tok]
        if tok in _TENS:
            return _TENS[tok]
        return None
    if len(tokens) == 2 and tokens[0] in _TENS and tokens[1] in _ONES and _ONES[tokens[1]] < 10:
        return _TENS[tokens[0]] + _ONES[tokens[1]]
    if len(tokens) >= 3 and tokens[0] == "one" and tokens[1] == "hundred":
        rem = _word_to_number(" ".join(tokens[2:]))
        return (100 + rem) if rem is not None else None
    return None


def _fmt_num(val: float) -> str:
    """Canonical string representation for a float or whole integer."""
    if abs(val - round(val)) < 1e-9:
        return str(int(round(val)))
    return f"{val:.6f}".rstrip("0").rstrip(".")


@dataclass(frozen=True)
class ExtractedFactTokens:
    """Normalized numbers, dates, clock times, and explicit units extracted from text."""

    numbers: set[str]
    dates: set[str]
    times: set[str]
    units: set[str]
    percent_numbers: set[str]


def extract_fact_tokens(text: str) -> ExtractedFactTokens:
    """Extract normalized dates, times, numbers (digits + words), and units from text."""
    working = text
    dates: set[str] = set()

    def _collect_date(match: re.Match[str]) -> str:
        raw = match.group(0)
        parsed = dateparser.parse(raw)
        if parsed is not None:
            dates.add(parsed.date().isoformat())
        else:
            dates.add(raw.strip())
        return " "

    for pat in (_ISO_DATE_RE, _MONTH_DATE_RE, _SLASH_DATE_RE):
        working = pat.sub(_collect_date, working)

    times: set[str] = set()

    def _collect_time(match: re.Match[str]) -> str:
        hh, mm = match.group(0).split(":")
        times.add(f"{int(hh):02d}:{int(mm):02d}")
        return " "

    working = _TIME_RE.sub(_collect_time, working)

    units: set[str] = set()
    for um in _UNIT_PHRASE_RE.finditer(working):
        nu = normalize_unit(um.group(0))
        if nu:
            units.add(nu)

    numbers: set[str] = set()
    percent_numbers: set[str] = set()

    for m in _DIGIT_NUM_RE.finditer(working):
        raw = m.group(0).replace(",", "")
        is_pct = raw.endswith("%")
        num_str = raw[:-1] if is_pct else raw
        try:
            canon = _fmt_num(float(num_str))
            numbers.add(canon)
            if is_pct:
                percent_numbers.add(canon)
                units.add("%")
        except ValueError:
            continue

    for wm in _NUM_WORD_RE.finditer(working):
        phrase = wm.group(0)
        # Skip hyphenated idioms like "one-time" where "one" is not a count
        end_idx = wm.end()
        if end_idx < len(working) and working[end_idx : end_idx + 5].lower() == "-time":
            continue
        parsed_num = _word_to_number(phrase)
        if parsed_num is not None:
            numbers.add(str(parsed_num))

    return ExtractedFactTokens(
        numbers=numbers,
        dates=dates,
        times=times,
        units=units,
        percent_numbers=percent_numbers,
    )


def normalize_comparable_value(value: str, unit: Optional[str] = None) -> tuple[set[str], set[str], Optional[str], str]:
    """Return canonical representation tuple for value+unit comparisons in Check 1 & Check 3."""
    tokens = extract_fact_tokens(value)
    norm_u = normalize_unit(unit)
    if norm_u is None and len(tokens.units) == 1:
        norm_u = next(iter(tokens.units))
    collapsed = re.sub(r"\s+", " ", value.strip().lower())
    return tokens.numbers, tokens.dates, norm_u, collapsed


def _mask_cited_doc_titles(
    statement: str,
    records: list[CitedSourceRecord],
    extra_titles: Optional[set[str]] = None,
) -> str:
    """Strip cited document titles from statement so title years ('Policy 2024') don't fail."""
    masked = statement
    title_set = {r.document.title for r in records if r.document.title}
    if extra_titles:
        title_set |= {t for t in extra_titles if t}
    titles = sorted(title_set, key=len, reverse=True)
    for title in titles:
        if title:
            masked = re.sub(re.escape(title), " ", masked, flags=re.IGNORECASE)
    return masked


def _check_single_answer_claim(
    ac: AnswerClaim,
    records: list[CitedSourceRecord],
    evidence_titles: Optional[set[str]] = None,
) -> list[Finding]:
    findings: list[Finding] = []

    extra_titles = evidence_titles if ac.kind == "conflict_note" else None
    statement_clean = _mask_cited_doc_titles(ac.statement, records, extra_titles=extra_titles)
    ac_tokens = extract_fact_tokens(f"{statement_clean} {ac.value}")
    ac_unit = normalize_unit(ac.unit)

    # Gather union of valid evidence tokens from cited ledger claims' value + quote
    src_numbers: set[str] = set()
    src_dates: set[str] = set()
    src_times: set[str] = set()
    src_units: set[str] = set()
    src_explicit_units: set[str] = set()
    src_percent_nums: set[str] = set()

    for rec in records:
        ev_text = f"{rec.claim.value} {rec.claim.quote}"
        tok = extract_fact_tokens(ev_text)
        src_numbers |= tok.numbers
        src_dates |= tok.dates
        src_times |= tok.times
        src_units |= tok.units
        src_percent_nums |= tok.percent_numbers
        cu = normalize_unit(rec.claim.unit)
        if cu:
            src_explicit_units.add(cu)
            src_units.add(cu)

    # 1. Dates check
    missing_dates = sorted(ac_tokens.dates - src_dates)
    if missing_dates:
        findings.append(
            Finding(
                check="NUMERIC_DATE",
                finding_type="DATE_MISMATCH",
                severity="ERROR",
                source="code",
                answer_claim_id=ac.answer_claim_id,
                message=f"Date(s) {missing_dates} not found in cited claim value or quote.",
                detail={
                    "claim_dates": sorted(ac_tokens.dates),
                    "source_dates": sorted(src_dates),
                    "missing_dates": missing_dates,
                },
            )
        )

    # 2. Clock times check (treated as numeric/time consistency)
    missing_times = sorted(ac_tokens.times - src_times)
    if missing_times:
        findings.append(
            Finding(
                check="NUMERIC_DATE",
                finding_type="NUMERIC_MISMATCH",
                severity="ERROR",
                source="code",
                answer_claim_id=ac.answer_claim_id,
                message=f"Time(s) {missing_times} not found in cited claim value or quote.",
                detail={
                    "claim_times": sorted(ac_tokens.times),
                    "source_times": sorted(src_times),
                    "missing_times": missing_times,
                },
            )
        )

    # 3. Numbers check
    missing_nums = sorted(ac_tokens.numbers - src_numbers)
    if missing_nums:
        findings.append(
            Finding(
                check="NUMERIC_DATE",
                finding_type="NUMERIC_MISMATCH",
                severity="ERROR",
                source="code",
                answer_claim_id=ac.answer_claim_id,
                message=f"Number(s) {missing_nums} not found in cited claim value or quote.",
                detail={
                    "claim_numbers": sorted(ac_tokens.numbers),
                    "source_numbers": sorted(src_numbers),
                    "missing_numbers": missing_nums,
                },
            )
        )

    # 4. Unit consistency check
    # Check ac.unit against cited claim units when cited claims carry explicit or value units.
    if ac_unit is not None:
        if src_explicit_units and ac_unit not in src_explicit_units and ac_unit not in src_units:
            findings.append(
                Finding(
                    check="NUMERIC_DATE",
                    finding_type="UNIT_MISMATCH",
                    severity="ERROR",
                    source="code",
                    answer_claim_id=ac.answer_claim_id,
                    message=f"Answer unit {ac.unit!r} does not match cited claim unit {sorted(src_explicit_units)!r}.",
                    detail={
                        "answer_unit": ac.unit,
                        "normalized_answer_unit": ac_unit,
                        "source_units": sorted(src_explicit_units or src_units),
                    },
                )
            )
        elif not src_explicit_units and src_units and ac_unit not in src_units:
            findings.append(
                Finding(
                    check="NUMERIC_DATE",
                    finding_type="UNIT_MISMATCH",
                    severity="ERROR",
                    source="code",
                    answer_claim_id=ac.answer_claim_id,
                    message=f"Answer unit {ac.unit!r} not supported by cited claim units {sorted(src_units)!r}.",
                    detail={
                        "answer_unit": ac.unit,
                        "normalized_answer_unit": ac_unit,
                        "source_units": sorted(src_units),
                    },
                )
            )

    # Also check value/statement extracted units (e.g. "24 weeks" vs "24 days")
    val_tokens = extract_fact_tokens(ac.value)
    unexpected_val_units = sorted(val_tokens.units - src_units) if src_units else []
    unexpected_stmt_units = sorted(ac_tokens.units - src_units) if (src_units or src_explicit_units) else []
    # Allow "days_per_week" to satisfy "day" / "week" and vice versa only if "days_per_week" matches source "days_per_week"
    def _compatible(u: str, allowed: set[str]) -> bool:
        if u in allowed:
            return True
        if u in {"day", "week"} and "days_per_week" in allowed:
            return True
        if u == "days_per_week" and {"day", "week"} <= allowed:
            return True
        return False

    bad_units = [u for u in set(unexpected_val_units + unexpected_stmt_units) if not _compatible(u, src_units)]
    if bad_units:
        # Avoid duplicate UNIT_MISMATCH if ac_unit check already emitted one
        if not any(f.finding_type == "UNIT_MISMATCH" for f in findings):
            findings.append(
                Finding(
                    check="NUMERIC_DATE",
                    finding_type="UNIT_MISMATCH",
                    severity="ERROR",
                    source="code",
                    answer_claim_id=ac.answer_claim_id,
                    message=f"Unit(s) {sorted(bad_units)} in statement/value mismatch cited source unit(s) {sorted(src_units)}.",
                    detail={
                        "answer_units": sorted(ac_tokens.units),
                        "source_units": sorted(src_units),
                        "mismatched_units": sorted(bad_units),
                    },
                )
            )

    # 5. Percent mismatch check: if source number was a percentage (70%) and claim wrote bare 70 without % or vice versa when numbers exist
    if ac_tokens.percent_numbers and not src_percent_nums and "%" not in src_units:
        if not any(f.finding_type == "UNIT_MISMATCH" for f in findings):
            findings.append(
                Finding(
                    check="NUMERIC_DATE",
                    finding_type="UNIT_MISMATCH",
                    severity="ERROR",
                    source="code",
                    answer_claim_id=ac.answer_claim_id,
                    message=f"Percentage value(s) {sorted(ac_tokens.percent_numbers)} cited from a non-percentage source.",
                    detail={
                        "claim_percent_numbers": sorted(ac_tokens.percent_numbers),
                        "source_units": sorted(src_units),
                    },
                )
            )

    return findings


def run_numeric_date_check(
    draft: DraftAnswer,
    valid_sources_by_answer: dict[str, list[str]],
    db_records: dict[str, CitedSourceRecord],
) -> list[Finding]:
    """Verify normalized numbers, dates, currencies, and units on every cited answer claim."""
    findings: list[Finding] = []
    evidence_titles = {ev.doc_title for ev in draft.evidence.values() if ev.doc_title}
    for ac in draft.claims:
        valid_ids = valid_sources_by_answer.get(ac.answer_claim_id, [])
        records = [db_records[sid] for sid in valid_ids if sid in db_records]
        if not records:
            continue
        findings.extend(_check_single_answer_claim(ac, records, evidence_titles=evidence_titles))
    return findings
