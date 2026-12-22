"""Pure deterministic Authority Calculus rules for Step 5 TruthGuard Resolver.

Zero LLM calls, zero database mutations, fixed-template explanations only.
Strict evaluation order:
1. STATUS -> 2. DATE -> 3. SCOPE -> 4. SUPERSESSION -> 5. AUTHORITY -> 6. RECENCY -> 7. FINAL -> 8. DISAGREEING LOWER TIER.
"""

from __future__ import annotations

import logging
import re
import time
from collections import defaultdict
from datetime import date
from typing import Any, Optional

from truthguard.critic.checks.ledger_pull_check import _scope_matches
from truthguard.critic.checks.numeric_date_check import (
    extract_fact_tokens,
    normalize_comparable_value,
)
from truthguard.resolver.config import (
    DEFAULT_AUTHORITY_TIER,
    effective_tier,
    get_supersession_min_confidence,
    tier_label,
    tier_name,
)
from truthguard.resolver.schemas import (
    Candidate,
    DisagreeingLowerTier,
    Elimination,
    Resolution,
    RuleStep,
)
from truthguard.retrieval.ledger_pull import PulledLinkRecord
from truthguard.retrieval.query_analysis import singularize_token

logger = logging.getLogger(__name__)

_SUBJECT_EMPLOYMENT_SCOPES = {
    "full-time",
    "full time",
    "contractor",
    "contractors",
    "consultant",
    "consultants",
    "probation",
    "director",
    "intern",
    "ug",
    "pg",
}


def values_match(
    val1: str,
    unit1: Optional[str],
    val2: str,
    unit2: Optional[str],
) -> bool:
    """Compare two claim values using the Critic's normalized numeric/unit/date logic."""
    n1, d1, nu1, raw1 = normalize_comparable_value(val1, unit1)
    n2, d2, nu2, raw2 = normalize_comparable_value(val2, unit2)

    if nu1 and nu2 and nu1 != nu2:
        return False

    if raw1 == raw2:
        return True

    t1 = extract_fact_tokens(val1).times
    t2 = extract_fact_tokens(val2).times
    if t1 or t2:
        return t1 == t2 and not (nu1 and nu2 and nu1 != nu2)

    if d1 or d2:
        return bool(d1 and d2 and d1 == d2)

    if n1 or n2:
        if not (n1 and n2 and n1 == n2):
            return False
        return True

    return False


def _distinct_value_buckets(candidates: list[Candidate]) -> list[list[Candidate]]:
    """Group candidates into distinct normalized value equivalents in deterministic order."""
    buckets: list[list[Candidate]] = []
    for cand in candidates:
        placed = False
        for bucket in buckets:
            rep = bucket[0]
            if values_match(cand.value, cand.unit, rep.value, rep.unit):
                bucket.append(cand)
                placed = True
                break
        if not placed:
            buckets.append([cand])
    return buckets


def _effective_start_date(c: Candidate) -> Optional[date]:
    """Effective start date per Rule 2: claim.effective_from -> doc.effective_date -> doc.issue_date."""
    if c.effective_from is not None:
        return c.effective_from
    if c.doc_effective_date is not None:
        return c.doc_effective_date
    return c.doc_issue_date


def _recency_date(c: Candidate) -> Optional[date]:
    """Recency comparison date per Rule 6: claim.effective_from -> doc.issue_date."""
    if c.effective_from is not None:
        return c.effective_from
    return c.doc_issue_date


def _fmt_val(value: str, unit: Optional[str]) -> str:
    return f"{value} {unit}".strip() if unit else value


def _candidate_sort_key(c: Candidate) -> tuple[int, int, int, str]:
    eff_t = effective_tier(c.authority_tier)
    rec = _recency_date(c)
    eff_s = _effective_start_date(c)
    rec_ord = rec.toordinal() if rec else -1
    eff_ord = eff_s.toordinal() if eff_s else -1
    return (eff_t, -rec_ord, -eff_ord, c.claim_id)


def _norm_scope_token(scope: str) -> str:
    return re.sub(r"\s+", " ", scope.strip().lower())


def _is_subject_redundant_scope(scope_str: str, subject: str) -> bool:
    """Return True when a non-null scope merely restates the ledger subject (e.g. domestic travel)."""
    low_scope = _norm_scope_token(scope_str)
    if low_scope in _SUBJECT_EMPLOYMENT_SCOPES:
        return False
    subj_words = {
        singularize_token(w) for w in re.findall(r"[a-z0-9]+", subject.lower()) if w
    }
    scope_words = {
        singularize_token(w) for w in re.findall(r"[a-z0-9]+", low_scope) if w
    }
    if not scope_words:
        return False
    return scope_words <= subj_words


def apply_status_rule(
    candidates: list[Candidate],
) -> tuple[list[Candidate], list[Elimination], RuleStep]:
    """Rule 1 (STATUS): Remove claims whose status != 'approved' or review_state == 'pending'."""
    survivors: list[Candidate] = []
    eliminations: list[Elimination] = []
    for c in candidates:
        st_low = (c.status or "").strip().lower()
        rev_low = (c.review_state or "auto_accepted").strip().lower()
        if st_low != "approved":
            eliminations.append(
                Elimination(
                    claim_id=c.claim_id,
                    value=c.value,
                    unit=c.unit,
                    doc_title=c.doc_title,
                    authority_tier=c.authority_tier,
                    reason_code="NOT_APPROVED",
                    rule="STATUS",
                    message=f"Claim status is '{c.status}' in {c.doc_title} (only 'approved' claims apply).",
                )
            )
        elif rev_low == "pending":
            eliminations.append(
                Elimination(
                    claim_id=c.claim_id,
                    value=c.value,
                    unit=c.unit,
                    doc_title=c.doc_title,
                    authority_tier=c.authority_tier,
                    reason_code="NOT_APPROVED",
                    rule="STATUS",
                    message=f"Claim in {c.doc_title} has review_state='pending' (awaiting human approval).",
                )
            )
        else:
            survivors.append(c)

    note = (
        f"Eliminated {len(eliminations)} unapproved/pending claim(s)."
        if eliminations
        else "All candidates are approved and accepted."
    )
    step = RuleStep(
        rule="STATUS",
        candidates_before=len(candidates),
        candidates_after=len(survivors),
        eliminated_count=len(eliminations),
        note=note,
    )
    return survivors, eliminations, step


def apply_date_rule(
    candidates: list[Candidate],
    as_of: date,
) -> tuple[list[Candidate], list[Elimination], RuleStep]:
    """Rule 2 (DATE): Remove claims not in force at as_of (NOT_YET_IN_FORCE or EXPIRED)."""
    survivors: list[Candidate] = []
    eliminations: list[Elimination] = []
    for c in candidates:
        eff_from = _effective_start_date(c)
        if eff_from is not None and eff_from > as_of:
            eliminations.append(
                Elimination(
                    claim_id=c.claim_id,
                    value=c.value,
                    unit=c.unit,
                    doc_title=c.doc_title,
                    authority_tier=c.authority_tier,
                    reason_code="NOT_YET_IN_FORCE",
                    rule="DATE",
                    message=f"Not yet in force on {as_of.isoformat()}; effective {eff_from.isoformat()} ({c.doc_title}).",
                )
            )
        elif c.effective_to is not None and c.effective_to < as_of:
            eliminations.append(
                Elimination(
                    claim_id=c.claim_id,
                    value=c.value,
                    unit=c.unit,
                    doc_title=c.doc_title,
                    authority_tier=c.authority_tier,
                    reason_code="EXPIRED",
                    rule="DATE",
                    message=f"Expired on {c.effective_to.isoformat()} before {as_of.isoformat()} ({c.doc_title}).",
                )
            )
        else:
            survivors.append(c)

    note = (
        f"Filtered {len(eliminations)} out-of-window claim(s) as of {as_of.isoformat()}."
        if eliminations
        else f"All {len(survivors)} candidate(s) are in force on {as_of.isoformat()}."
    )
    step = RuleStep(
        rule="DATE",
        candidates_before=len(candidates),
        candidates_after=len(survivors),
        eliminated_count=len(eliminations),
        note=note,
    )
    return survivors, eliminations, step


def apply_scope_rule(
    candidates: list[Candidate],
    asker_scope: Optional[str],
    ledger_key: tuple[str, str],
) -> tuple[list[Candidate], list[Elimination], RuleStep, Optional[dict[str, Any]]]:
    """Rule 3 (SCOPE): Filter to asker_scope if given, or detect SCOPE_UNRESOLVED ambiguity."""
    if not candidates:
        step = RuleStep(
            rule="SCOPE",
            candidates_before=0,
            candidates_after=0,
            eliminated_count=0,
            note="No candidates remaining to evaluate scope.",
        )
        return [], [], step, None

    subject = ledger_key[0]
    clean_asker = asker_scope.strip() if asker_scope and asker_scope.strip() else None

    if clean_asker is not None:
        survivors: list[Candidate] = []
        eliminations: list[Elimination] = []
        for c in candidates:
            if c.scope is not None and not _scope_matches(c.scope, clean_asker):
                eliminations.append(
                    Elimination(
                        claim_id=c.claim_id,
                        value=c.value,
                        unit=c.unit,
                        doc_title=c.doc_title,
                        authority_tier=c.authority_tier,
                        reason_code="SCOPE_MISMATCH",
                        rule="SCOPE",
                        message=f"Claim applies to scope '{c.scope}', which does not match asker scope '{clean_asker}' ({c.doc_title}).",
                    )
                )
            else:
                survivors.append(c)
        note = (
            f"Removed {len(eliminations)} claim(s) outside scope '{clean_asker}'."
            if eliminations
            else f"All {len(survivors)} candidate(s) apply to scope '{clean_asker}'."
        )
        step = RuleStep(
            rule="SCOPE",
            candidates_before=len(candidates),
            candidates_after=len(survivors),
            eliminated_count=len(eliminations),
            note=note,
        )
        return survivors, eliminations, step, None

    # No asker_scope supplied: inspect non-redundant scopes among surviving claims
    non_redundant_by_norm: dict[str, list[Candidate]] = defaultdict(list)
    display_by_norm: dict[str, str] = {}
    unscoped_cands: list[Candidate] = []
    for c in candidates:
        if c.scope and c.scope.strip() and not _is_subject_redundant_scope(c.scope, subject):
            ns = _norm_scope_token(c.scope)
            non_redundant_by_norm[ns].append(c)
            display_by_norm.setdefault(ns, c.scope.strip())
        else:
            unscoped_cands.append(c)

    distinct_scopes = sorted(display_by_norm.values(), key=lambda s: s.lower())
    distinct_norm_count = len(non_redundant_by_norm)

    has_multi_scope = distinct_norm_count > 1
    has_scoped_unscoped_conflict = (
        distinct_norm_count == 1
        and len(unscoped_cands) > 0
        and len(_distinct_value_buckets(candidates)) > 1
    )

    if has_multi_scope or has_scoped_unscoped_conflict:
        scope_parts: list[str] = []
        for ns, clist in sorted(non_redundant_by_norm.items()):
            vals = ", ".join(sorted({_fmt_val(x.value, x.unit) for x in clist}))
            scope_parts.append(f"{display_by_norm[ns]} ({vals})")
        if unscoped_cands:
            vals = ", ".join(sorted({_fmt_val(x.value, x.unit) for x in unscoped_cands}))
            scope_parts.append(f"general/unspecified ({vals})")
        summary_txt = "; ".join(scope_parts)
        step = RuleStep(
            rule="SCOPE",
            candidates_before=len(candidates),
            candidates_after=len(candidates),
            eliminated_count=0,
            note=f"Ambiguous without asker_scope: multiple applicable scopes ({summary_txt}).",
        )
        return (
            candidates,
            [],
            step,
            {
                "scope_options": distinct_scopes,
                "explanation": (
                    f"Asker scope not specified for ({ledger_key[0]}, {ledger_key[1]}); "
                    f"claims apply to different scopes: {summary_txt}."
                ),
            },
        )

    note = (
        f"All candidates share scope '{distinct_scopes[0]}'."
        if distinct_scopes
        else "No conflicting scope restrictions remain."
    )
    step = RuleStep(
        rule="SCOPE",
        candidates_before=len(candidates),
        candidates_after=len(candidates),
        eliminated_count=0,
        note=note,
    )
    return candidates, [], step, None


def apply_supersession_rule(
    candidates: list[Candidate],
    links: list[PulledLinkRecord],
    sup_min_conf: Optional[float] = None,
    external_candidates: Optional[list[Candidate]] = None,
) -> tuple[
    list[Candidate],
    list[Elimination],
    RuleStep,
    bool,
    list[DisagreeingLowerTier],
]:
    """Rule 4 (SUPERSESSION): Apply valid DAG supersession links; block lower-tier overrides & cycles."""
    threshold = (
        sup_min_conf if sup_min_conf is not None else get_supersession_min_confidence()
    )
    cand_by_id = {c.claim_id: c for c in candidates}
    ext_by_id = {c.claim_id: c for c in (external_candidates or ()) if c.claim_id not in cand_by_id}
    valid_edges: list[tuple[Candidate, Candidate, PulledLinkRecord]] = []
    notes: list[str] = []
    blocked_lower_tiers: list[DisagreeingLowerTier] = []

    for lr in links:
        if (lr.link.link_type or "").strip().lower() != "supersedes":
            continue
        new_id = str(lr.new_claim.claim_id)
        old_id = str(lr.old_claim.claim_id)
        if old_id not in cand_by_id:
            continue
        new_c = cand_by_id.get(new_id) or ext_by_id.get(new_id)
        if new_c is None:
            continue
        old_c = cand_by_id[old_id]
        method = (lr.link.method or "").strip()
        is_explicit = method.lower() == "explicit"
        conf = float(lr.link.confidence)

        if not is_explicit and conf < threshold:
            notes.append(
                f"Ignored {method or 'implicit'} link ({new_c.doc_title} -> {old_c.doc_title}) "
                f"with confidence {conf:.2f} below SUPERSESSION_MIN_CONFIDENCE ({threshold:.2f})."
            )
            continue

        new_t = effective_tier(new_c.authority_tier)
        old_t = effective_tier(old_c.authority_tier)
        if new_t > old_t:
            msg = (
                f"Disagrees with the official source: {tier_label(new_t)} ({new_c.doc_title}) "
                f"cannot supersede higher-authority {tier_label(old_t)} ({old_c.doc_title})."
            )
            blocked_lower_tiers.append(DisagreeingLowerTier(candidate=new_c, reason=msg))
            notes.append(msg)
            continue

        valid_edges.append((new_c, old_c, lr))

    # Cycle detection via 3-color DFS over valid directed edges (new -> old)
    adj: dict[str, list[str]] = defaultdict(list)
    for new_c, old_c, _ in valid_edges:
        adj[new_c.claim_id].append(old_c.claim_id)

    color: dict[str, int] = {}

    def _has_cycle(node: str) -> bool:
        state = color.get(node, 0)
        if state == 1:
            return True
        if state == 2:
            return False
        color[node] = 1
        for nxt in adj.get(node, []):
            if _has_cycle(nxt):
                return True
        color[node] = 2
        return False

    cycle_found = any(_has_cycle(cid) for cid in sorted(cand_by_id.keys()) if color.get(cid, 0) == 0)
    if cycle_found:
        notes.append("Supersession cycle detected among candidate claims; halting automatic elimination.")
        step = RuleStep(
            rule="SUPERSESSION",
            candidates_before=len(candidates),
            candidates_after=len(candidates),
            eliminated_count=0,
            note=" ".join(notes),
        )
        return candidates, [], step, True, blocked_lower_tiers

    # Follow chains cleanly: eliminate any claim targeted by a valid incoming supersession edge
    best_edge_for_old: dict[str, tuple[Candidate, PulledLinkRecord]] = {}
    for new_c, old_c, lr in valid_edges:
        existing = best_edge_for_old.get(old_c.claim_id)
        if existing is None:
            best_edge_for_old[old_c.claim_id] = (new_c, lr)
        else:
            ex_new, ex_lr = existing
            if (
                effective_tier(new_c.authority_tier),
                -float(lr.link.confidence),
                new_c.claim_id,
            ) < (
                effective_tier(ex_new.authority_tier),
                -float(ex_lr.link.confidence),
                ex_new.claim_id,
            ):
                best_edge_for_old[old_c.claim_id] = (new_c, lr)

    survivors: list[Candidate] = []
    eliminations: list[Elimination] = []
    for c in candidates:
        if c.claim_id in best_edge_for_old:
            new_c, lr = best_edge_for_old[c.claim_id]
            method = (lr.link.method or "").strip()
            if method.lower() == "explicit":
                msg = f"{new_c.doc_title} supersedes {c.doc_title} (explicit link)."
            else:
                msg = (
                    f"{new_c.doc_title} supersedes {c.doc_title} "
                    f"({method or 'implicit'}, confidence={lr.link.confidence:.2f})."
                )
            eliminations.append(
                Elimination(
                    claim_id=c.claim_id,
                    value=c.value,
                    unit=c.unit,
                    doc_title=c.doc_title,
                    authority_tier=c.authority_tier,
                    reason_code="SUPERSEDED",
                    rule="SUPERSESSION",
                    message=msg,
                    beaten_by=new_c.claim_id,
                    beaten_by_doc_title=new_c.doc_title,
                )
            )
            notes.append(msg)
        else:
            survivors.append(c)

    if not notes:
        notes.append("No active supersession links applied.")
    step = RuleStep(
        rule="SUPERSESSION",
        candidates_before=len(candidates),
        candidates_after=len(survivors),
        eliminated_count=len(eliminations),
        note=" ".join(notes),
    )
    return survivors, eliminations, step, False, blocked_lower_tiers


def apply_authority_rule(
    candidates: list[Candidate],
) -> tuple[list[Candidate], list[Elimination], RuleStep]:
    """Rule 5 (AUTHORITY): When differing values remain, keep lowest authority_tier (null -> 3)."""
    if len(candidates) <= 1:
        step = RuleStep(
            rule="AUTHORITY",
            candidates_before=len(candidates),
            candidates_after=len(candidates),
            eliminated_count=0,
            note="Single or zero candidate remaining.",
        )
        return candidates, [], step

    buckets = _distinct_value_buckets(candidates)
    if len(buckets) <= 1:
        step = RuleStep(
            rule="AUTHORITY",
            candidates_before=len(candidates),
            candidates_after=len(candidates),
            eliminated_count=0,
            note="All remaining candidates agree on normalized value; no authority elimination required.",
        )
        return candidates, [], step

    best_tier = min(effective_tier(c.authority_tier) for c in candidates)
    survivors = [c for c in candidates if effective_tier(c.authority_tier) == best_tier]
    survivors_sorted = sorted(survivors, key=_candidate_sort_key)
    rep_winner = survivors_sorted[0]

    eliminations: list[Elimination] = []
    for c in candidates:
        c_tier = effective_tier(c.authority_tier)
        if c_tier > best_tier:
            msg = (
                f"{tier_label(best_tier)} ({rep_winner.doc_title}) outranks "
                f"{tier_label(c_tier)} ({c.doc_title})."
            )
            eliminations.append(
                Elimination(
                    claim_id=c.claim_id,
                    value=c.value,
                    unit=c.unit,
                    doc_title=c.doc_title,
                    authority_tier=c.authority_tier,
                    reason_code="LOWER_AUTHORITY",
                    rule="AUTHORITY",
                    message=msg,
                    beaten_by=rep_winner.claim_id,
                    beaten_by_doc_title=rep_winner.doc_title,
                )
            )

    note = (
        f"Kept {len(survivors)} candidate(s) at best {tier_label(best_tier)}; eliminated {len(eliminations)} lower-tier claim(s)."
        if eliminations
        else f"All {len(survivors)} remaining claim(s) share {tier_label(best_tier)}."
    )
    step = RuleStep(
        rule="AUTHORITY",
        candidates_before=len(candidates),
        candidates_after=len(survivors),
        eliminated_count=len(eliminations),
        note=note,
    )
    return survivors, eliminations, step


def apply_recency_rule(
    candidates: list[Candidate],
) -> tuple[list[Candidate], list[Elimination], RuleStep, Optional[str]]:
    """Rule 6 (RECENCY): Among differing same-tier claims, keep latest effective_from/issue_date if unambiguous."""
    if len(candidates) <= 1:
        step = RuleStep(
            rule="RECENCY",
            candidates_before=len(candidates),
            candidates_after=len(candidates),
            eliminated_count=0,
            note="Single or zero candidate remaining.",
        )
        return candidates, [], step, None

    buckets = _distinct_value_buckets(candidates)
    if len(buckets) <= 1:
        step = RuleStep(
            rule="RECENCY",
            candidates_before=len(candidates),
            candidates_after=len(candidates),
            eliminated_count=0,
            note="All remaining candidates agree on value.",
        )
        return candidates, [], step, None

    dates = [_recency_date(c) for c in candidates]
    if any(d is None for d in dates):
        step = RuleStep(
            rule="RECENCY",
            candidates_before=len(candidates),
            candidates_after=len(candidates),
            eliminated_count=0,
            note="Cannot compare recency reliably because one or more competing claims lack effective/issue dates.",
        )
        return candidates, [], step, "MISSING_RECENCY_DATE"

    non_null_dates = [d for d in dates if d is not None]
    max_dt = max(non_null_dates)
    at_max = [c for c, dt in zip(candidates, non_null_dates) if dt == max_dt]
    at_max_buckets = _distinct_value_buckets(at_max)

    if len(at_max_buckets) > 1 or len(at_max) == len(candidates):
        step = RuleStep(
            rule="RECENCY",
            candidates_before=len(candidates),
            candidates_after=len(candidates),
            eliminated_count=0,
            note=(
                f"Latest date {max_dt.isoformat()} is shared by competing claims with different values; "
                "refusing to guess."
            ),
        )
        return candidates, [], step, "SAME_TIER_SAME_DATE_CONFLICT"

    best_recent = sorted(at_max, key=_candidate_sort_key)[0]
    eliminations: list[Elimination] = []
    for c, dt in zip(candidates, non_null_dates):
        if dt < max_dt:
            eliminations.append(
                Elimination(
                    claim_id=c.claim_id,
                    value=c.value,
                    unit=c.unit,
                    doc_title=c.doc_title,
                    authority_tier=c.authority_tier,
                    reason_code="OLDER_SAME_TIER",
                    rule="RECENCY",
                    message=(
                        f"Newer same-tier claim from {best_recent.doc_title} (effective {max_dt.isoformat()}) "
                        f"supersedes {c.doc_title} (effective {dt.isoformat()})."
                    ),
                    beaten_by=best_recent.claim_id,
                    beaten_by_doc_title=best_recent.doc_title,
                )
            )

    step = RuleStep(
        rule="RECENCY",
        candidates_before=len(candidates),
        candidates_after=len(at_max),
        eliminated_count=len(eliminations),
        note=f"Kept {len(at_max)} candidate(s) dated {max_dt.isoformat()}; eliminated {len(eliminations)} older same-tier claim(s).",
    )
    return at_max, eliminations, step, None


def _build_resolved_explanation(
    winner: Candidate,
    eliminations: list[Elimination],
    corroborating: list[Candidate],
    disagreeing_lower_tier: list[DisagreeingLowerTier],
) -> str:
    """Assemble deterministic fixed-template explanation citing concrete rules & documents."""
    parts: list[str] = []

    sup_elims = [e for e in eliminations if e.reason_code == "SUPERSEDED" and e.beaten_by == winner.claim_id]
    if sup_elims:
        parts.append("; ".join(e.message for e in sup_elims))

    auth_elims = [e for e in eliminations if e.reason_code == "LOWER_AUTHORITY"]
    if auth_elims:
        loser_descs = ", ".join(
            f"{tier_label(e.authority_tier)} {e.doc_title}" for e in auth_elims
        )
        parts.append(
            f"{tier_label(winner.authority_tier)} ({winner.doc_title}) outranks {loser_descs}"
        )

    rec_elims = [e for e in eliminations if e.reason_code == "OLDER_SAME_TIER"]
    if rec_elims:
        w_dt = _recency_date(winner)
        w_dt_str = w_dt.isoformat() if w_dt else "latest date"
        parts.append(
            f"{winner.doc_title} ({w_dt_str}) is more recent than {len(rec_elims)} older same-tier claim(s)"
        )

    date_elims = [e for e in eliminations if e.reason_code in {"NOT_YET_IN_FORCE", "EXPIRED"}]
    if date_elims:
        parts.append(
            f"{len(date_elims)} competing claim(s) excluded by date window"
        )

    status_elims = [e for e in eliminations if e.reason_code == "NOT_APPROVED"]
    if status_elims:
        parts.append(
            f"{len(status_elims)} unapproved/pending claim(s) excluded"
        )

    if not parts:
        eff_dt = _effective_start_date(winner)
        dt_note = f", effective {eff_dt.isoformat()}" if eff_dt else ""
        parts.append(
            f"Resolved to {tier_label(winner.authority_tier)} {winner.doc_title}{dt_note}"
        )

    if corroborating:
        corr_docs = ", ".join(c.doc_title for c in corroborating)
        parts.append(f"Corroborated by {corr_docs} (same value: {_fmt_val(winner.value, winner.unit)})")

    if disagreeing_lower_tier:
        dis_docs = ", ".join(
            f"{d.candidate.doc_title} ({_fmt_val(d.candidate.value, d.candidate.unit)})"
            for d in disagreeing_lower_tier
        )
        parts.append(f"Lower-tier disagreement noted from {dis_docs}")

    return ". ".join(p.rstrip(".") for p in parts) + "."


def resolve_key_claims(
    ledger_key: tuple[str, str],
    candidates: list[Candidate],
    links: list[PulledLinkRecord],
    as_of: date,
    asker_scope: Optional[str] = None,
    sup_min_conf: Optional[float] = None,
    external_candidates: Optional[list[Candidate]] = None,
) -> tuple[Resolution, dict[str, float]]:
    """Run Steps 1..8 of the Authority Calculus deterministically for one (subject, attribute) key."""
    timings: dict[str, float] = {}
    rule_trail: list[RuleStep] = []
    all_eliminations: list[Elimination] = []

    ordered_initial = sorted(candidates, key=_candidate_sort_key)
    initial_ids = {c.claim_id for c in ordered_initial}
    filtered_external = [
        ec for ec in (external_candidates or ()) if ec.claim_id not in initial_ids
    ]

    # 1. STATUS
    t0 = time.perf_counter()
    c_status, e_status, s_status = apply_status_rule(ordered_initial)
    timings["STATUS"] = round((time.perf_counter() - t0) * 1000.0, 3)
    all_eliminations.extend(e_status)
    rule_trail.append(s_status)

    # 2. DATE
    t1 = time.perf_counter()
    c_date, e_date, s_date = apply_date_rule(c_status, as_of)
    timings["DATE"] = round((time.perf_counter() - t1) * 1000.0, 3)
    all_eliminations.extend(e_date)
    rule_trail.append(s_date)

    # 3. SCOPE
    t2 = time.perf_counter()
    c_scope, e_scope, s_scope, scope_unresolved_info = apply_scope_rule(
        c_date, asker_scope, ledger_key
    )
    timings["SCOPE"] = round((time.perf_counter() - t2) * 1000.0, 3)
    all_eliminations.extend(e_scope)
    rule_trail.append(s_scope)

    in_force_scoped = list(c_scope)

    if scope_unresolved_info is not None:
        return (
            Resolution(
                ledger_key=ledger_key,
                outcome="SCOPE_UNRESOLVED",
                remaining_candidates=c_scope,
                scope_options=scope_unresolved_info["scope_options"],
                eliminated=all_eliminations,
                rule_trail=rule_trail,
                explanation=scope_unresolved_info["explanation"],
            ),
            timings,
        )

    # 4. SUPERSESSION
    t3 = time.perf_counter()
    c_sup, e_sup, s_sup, cycle_detected, blocked_lower_tiers = apply_supersession_rule(
        c_scope,
        links,
        sup_min_conf=sup_min_conf,
        external_candidates=filtered_external,
    )
    timings["SUPERSESSION"] = round((time.perf_counter() - t3) * 1000.0, 3)
    all_eliminations.extend(e_sup)
    rule_trail.append(s_sup)

    if cycle_detected:
        return (
            Resolution(
                ledger_key=ledger_key,
                outcome="NEEDS_REVIEW",
                remaining_candidates=c_sup,
                eliminated=all_eliminations,
                disagreeing_lower_tier=blocked_lower_tiers,
                rule_trail=rule_trail,
                explanation=(
                    f"Supersession cycle detected for ({ledger_key[0]}, {ledger_key[1]}); "
                    "cannot determine a single authoritative claim without manual review."
                ),
                needs_review_reason="SUPERSESSION_CYCLE",
            ),
            timings,
        )

    # 5. AUTHORITY
    t4 = time.perf_counter()
    c_auth, e_auth, s_auth = apply_authority_rule(c_sup)
    timings["AUTHORITY"] = round((time.perf_counter() - t4) * 1000.0, 3)
    all_eliminations.extend(e_auth)
    rule_trail.append(s_auth)

    # 6. RECENCY
    t5 = time.perf_counter()
    c_rec, e_rec, s_rec, rec_review_reason = apply_recency_rule(c_auth)
    timings["RECENCY"] = round((time.perf_counter() - t5) * 1000.0, 3)
    all_eliminations.extend(e_rec)
    rule_trail.append(s_rec)

    # 7. FINAL
    final_buckets = _distinct_value_buckets(c_rec)
    if len(c_rec) == 0 or len(final_buckets) == 0:
        if not ordered_initial:
            expl = f"No claims exist in the Truth Ledger for ({ledger_key[0]}, {ledger_key[1]})."
        else:
            rules_used = ", ".join(dict.fromkeys(e.rule for e in all_eliminations))
            expl = (
                f"No applicable claim remains for ({ledger_key[0]}, {ledger_key[1]}) "
                f"on {as_of.isoformat()}; all {len(ordered_initial)} claim(s) were eliminated by {rules_used}."
            )
        return (
            Resolution(
                ledger_key=ledger_key,
                outcome="NO_APPLICABLE_CLAIM",
                eliminated=all_eliminations,
                disagreeing_lower_tier=blocked_lower_tiers,
                rule_trail=rule_trail,
                explanation=expl,
            ),
            timings,
        )

    if len(final_buckets) > 1:
        competing_desc = "; ".join(
            f"{c.doc_title} ({tier_label(c.authority_tier)}: {_fmt_val(c.value, c.unit)})"
            for c in c_rec
        )
        return (
            Resolution(
                ledger_key=ledger_key,
                outcome="NEEDS_REVIEW",
                remaining_candidates=c_rec,
                eliminated=all_eliminations,
                disagreeing_lower_tier=blocked_lower_tiers,
                rule_trail=rule_trail,
                explanation=(
                    f"Cannot resolve ({ledger_key[0]}, {ledger_key[1]}) deterministically; "
                    f"competing same-authority claims remain: {competing_desc}."
                ),
                needs_review_reason=rec_review_reason or "COMPETING_EQUAL_CLAIMS",
            ),
            timings,
        )

    # Single normalized value -> RESOLVED
    sorted_survivors = sorted(c_rec, key=_candidate_sort_key)
    winner = sorted_survivors[0]
    corroborating = sorted_survivors[1:]
    winner_eff_tier = effective_tier(winner.authority_tier)

    # 8. DISAGREEING LOWER TIER: collect in-force, approved lower-tier claims with differing values
    disagreeing_map: dict[str, DisagreeingLowerTier] = {
        d.candidate.claim_id: d
        for d in blocked_lower_tiers
        if not values_match(d.candidate.value, d.candidate.unit, winner.value, winner.unit)
    }
    for c in in_force_scoped:
        if c.claim_id == winner.claim_id or c.claim_id in disagreeing_map:
            continue
        if effective_tier(c.authority_tier) > winner_eff_tier and not values_match(
            c.value, c.unit, winner.value, winner.unit
        ):
            disagreeing_map[c.claim_id] = DisagreeingLowerTier(
                candidate=c,
                reason=(
                    f"Disagrees with the official source ({tier_name(c.authority_tier)}: "
                    f"{c.doc_title} states {_fmt_val(c.value, c.unit)})"
                ),
            )
    disagreeing = sorted(disagreeing_map.values(), key=lambda d: _candidate_sort_key(d.candidate))

    explanation = _build_resolved_explanation(
        winner=winner,
        eliminations=all_eliminations,
        corroborating=corroborating,
        disagreeing_lower_tier=disagreeing,
    )
    return (
        Resolution(
            ledger_key=ledger_key,
            outcome="RESOLVED",
            winner=winner,
            corroborating=corroborating,
            eliminated=all_eliminations,
            disagreeing_lower_tier=disagreeing,
            rule_trail=rule_trail,
            explanation=explanation,
        ),
        timings,
    )
