"""Calibrate KEY_MERGE_MIN on Nexora ledger keys and synthetic attribute pairs."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Optional

from sqlalchemy import func, select

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from truthguard.ledger.db import get_session  # noqa: E402
from truthguard.ledger.models import Claim  # noqa: E402
from truthguard.retrieval.query_analysis import (  # noqa: E402
    DEFAULT_KEY_MERGE_MIN,
    get_key_merge_min,
    is_structural_meta_predicate,
    key_merge_similarity,
    normalize_attribute,
    normalize_unit,
)

SHOULD_MERGE_PAIRS: list[tuple[tuple[str, str, Optional[str]], tuple[str, str, Optional[str]], str]] = [
    (
        ("full-time employee", "annual_leave", "days"),
        ("full-time employee", "annual_leave_entitlement", "days"),
        "annual_leave vs annual_leave_entitlement",
    ),
    (
        ("full-time employees", "annual_leave_allocation", "days"),
        ("full-time employee", "annual_leave", "days"),
        "annual_leave_allocation vs annual_leave",
    ),
    (
        ("unused annual leave", "carry_forward_leave", "days"),
        ("unused annual leave", "carry_forward_days", "days"),
        "carry_forward_leave vs carry_forward_days",
    ),
    (
        ("unused annual leave", "carry_forward_limit", "days"),
        ("unused annual leave", "max_carry_forward", "days"),
        "carry_forward_limit vs max_carry_forward",
    ),
    (
        ("full-time employee", "sick_leave", "days"),
        ("full-time employee", "sick_leave_entitlement", "days"),
        "sick_leave vs sick_leave_entitlement",
    ),
    (
        ("Female employees", "maternity_leave", "weeks"),
        ("female employees", "maternity_leave_entitlement", "weeks"),
        "maternity_leave vs maternity_leave_entitlement",
    ),
    (
        ("Maternity leave", "leave_duration", "weeks"),
        ("Female employees", "maternity_leave", "weeks"),
        "Maternity leave/leave_duration vs maternity_leave",
    ),
    (
        ("Core working hours", "core_hours", "IST"),
        ("working hours", "core_working_hours", "IST"),
        "core_hours vs core_working_hours",
    ),
    (
        ("security incident", "incident_reporting_deadline", "hours"),
        ("security incident", "reporting_deadline", "hours"),
        "incident_reporting_deadline vs reporting_deadline",
    ),
]

SHOULD_NOT_MERGE_PAIRS: list[tuple[tuple[str, str, Optional[str]], tuple[str, str, Optional[str]], str]] = [
    (
        ("full-time employee", "annual_leave", "days"),
        ("full-time employee", "sick_leave", "days"),
        "annual_leave vs sick_leave",
    ),
    (
        ("Female employees", "maternity_leave", "weeks"),
        ("full-time employee", "annual_leave", "days"),
        "maternity_leave (weeks) vs annual_leave (days)",
    ),
    (
        ("Female employees", "maternity_leave", None),
        ("full-time employee", "annual_leave", None),
        "maternity_leave vs annual_leave (no unit)",
    ),
    (
        ("annual leave", "advance_application_period", "days"),
        ("full-time employee", "annual_leave", "days"),
        "advance_application_period vs annual_leave",
    ),
    (
        ("unused annual leave", "carry_forward_limit", "days"),
        ("full-time employee", "annual_leave", "days"),
        "carry_forward_limit vs annual_leave",
    ),
    (
        ("Employees on probation", "annual_leave_accrual_rate", "days"),
        ("full-time employee", "annual_leave", "days"),
        "annual_leave_accrual_rate (probation) vs annual_leave",
    ),
    (
        ("passwords", "minimum_length", "characters"),
        ("passwords", "change_frequency", "days"),
        "minimum_length vs change_frequency",
    ),
    (
        ("Employees", "leave_duration", "days"),
        ("Employees", "leave_duration", "weeks"),
        "identical key with incompatible units (days vs weeks)",
    ),
]


def main() -> int:
    configured_min = get_key_merge_min()
    should_rows = []
    should_not_rows = []

    for (s1, a1, u1), (s2, a2, u2), label in SHOULD_MERGE_PAIRS:
        score, detail = key_merge_similarity((s1, a1), (s2, a2), unit1=u1, unit2=u2)
        should_rows.append(
            {
                "label": label,
                "norm_a1": normalize_attribute(a1),
                "norm_a2": normalize_attribute(a2),
                "score": score,
                "cos_attr": detail.get("cos_attr"),
                "rf_attr": detail.get("rf_attr"),
                "cos_full": detail.get("cos_full"),
                "rf_full": detail.get("rf_full"),
                "passes": score >= configured_min,
            }
        )

    for (s1, a1, u1), (s2, a2, u2), label in SHOULD_NOT_MERGE_PAIRS:
        score, detail = key_merge_similarity((s1, a1), (s2, a2), unit1=u1, unit2=u2)
        should_not_rows.append(
            {
                "label": label,
                "norm_a1": normalize_attribute(a1),
                "norm_a2": normalize_attribute(a2),
                "score": score,
                "veto": detail.get("veto"),
                "cos_attr": detail.get("cos_attr"),
                "rf_attr": detail.get("rf_attr"),
                "correctly_separated": score < configured_min,
            }
        )

    min_should = min(r["score"] for r in should_rows)
    max_should_not = max(r["score"] for r in should_not_rows)
    midpoint = round((min_should + max_should_not) / 2.0, 4)

    db_candidates_above_75 = []
    with get_session() as session:
        rows = session.execute(
            select(
                Claim.subject,
                Claim.predicate,
                Claim.unit,
                func.count(Claim.claim_id),
            )
            .group_by(Claim.subject, Claim.predicate, Claim.unit)
            .order_by(Claim.subject, Claim.predicate)
        ).all()

    by_key: dict[tuple[str, str], set[str]] = {}
    for s, a, u, _cnt in rows:
        bucket = by_key.setdefault((str(s), str(a)), set())
        nu = normalize_unit(u)
        if nu:
            bucket.add(nu)

    distinct_keys = sorted(by_key.keys())
    for i in range(len(distinct_keys)):
        k1 = distinct_keys[i]
        if is_structural_meta_predicate(k1[1]):
            continue
        for j in range(i + 1, len(distinct_keys)):
            k2 = distinct_keys[j]
            if is_structural_meta_predicate(k2[1]):
                continue
            sc, det = key_merge_similarity(
                k1, k2, unit1=by_key[k1], unit2=by_key[k2]
            )
            if sc >= 0.75:
                db_candidates_above_75.append(
                    {
                        "key_1": [k1[0], k1[1]],
                        "key_2": [k2[0], k2[1]],
                        "score": sc,
                        "merge": sc >= configured_min,
                        "detail": det,
                    }
                )
    db_candidates_above_75.sort(key=lambda r: (-r["score"], r["key_1"], r["key_2"]))

    report = {
        "calibrated_KEY_MERGE_MIN": configured_min,
        "default_KEY_MERGE_MIN": DEFAULT_KEY_MERGE_MIN,
        "min_should_merge_score": min_should,
        "max_should_not_merge_score": max_should_not,
        "separation_margin": round(min_should - max_should_not, 4),
        "recommended_midpoint": midpoint,
        "should_merge": should_rows,
        "should_not_merge": should_not_rows,
        "live_db_distinct_keys": len(distinct_keys),
        "live_db_pairs_ge_0_75": db_candidates_above_75,
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
