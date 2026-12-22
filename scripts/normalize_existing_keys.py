"""Find and optionally merge near-duplicate (subject, attribute) keys in Postgres Truth Ledger."""

from __future__ import annotations

import argparse
import re
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from sqlalchemy import func, select
from sqlalchemy.orm import Session

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from truthguard.ledger.db import get_session  # noqa: E402
from truthguard.ledger.models import Claim  # noqa: E402
from truthguard.retrieval.query_analysis import (  # noqa: E402
    _units_are_incompatible,
    get_key_merge_min,
    is_structural_meta_predicate,
    key_merge_similarity,
    normalize_attribute,
    normalize_subject,
    normalize_unit,
)


@dataclass
class KeyGroup:
    subject: str
    attribute: str
    count: int
    units: set[str]


def _pick_canonical_target(members: list[KeyGroup]) -> tuple[str, str]:
    """Choose the clearest canonical (subject, attribute) representing a key cluster."""
    attr_votes: dict[str, int] = defaultdict(int)
    subj_votes: dict[str, int] = defaultdict(int)

    for m in members:
        na = normalize_attribute(m.attribute)
        ns = normalize_subject(m.subject)
        attr_votes[na] += m.count
        subj_votes[ns] += m.count

    # Prefer attributes not ending in generic placeholder words unless it is the only candidate
    best_attr = sorted(
        attr_votes.keys(),
        key=lambda a: (
            a == "leave",  # avoid collapsing specific leave types into generic "leave"
            -attr_votes[a],
            len(a),
            a,
        ),
    )[0]
    best_subj = sorted(
        subj_votes.keys(),
        key=lambda s: (
            len(s),
            -subj_votes[s],
            s,
        ),
    )[0]
    return best_subj, best_attr


def compute_merge_plan(
    session: Session,
    *,
    key_merge_min: Optional[float] = None,
) -> tuple[list[tuple[KeyGroup, tuple[str, str], float]], dict[str, int]]:
    """Compute idempotent dry-run normalization and merge plan without modifying Postgres."""
    threshold = key_merge_min if key_merge_min is not None else get_key_merge_min()

    raw_rows = session.execute(
        select(
            Claim.subject,
            Claim.predicate,
            Claim.unit,
            func.count(Claim.claim_id),
        )
        .group_by(Claim.subject, Claim.predicate, Claim.unit)
        .order_by(Claim.subject, Claim.predicate)
    ).all()

    by_pair: dict[tuple[str, str], KeyGroup] = {}
    for sub, pred, unit, cnt in raw_rows:
        pair = (str(sub), str(pred))
        grp = by_pair.get(pair)
        if grp is None:
            grp = KeyGroup(subject=pair[0], attribute=pair[1], count=0, units=set())
            by_pair[pair] = grp
        grp.count += int(cnt)
        nu = normalize_unit(unit)
        if nu:
            grp.units.add(nu)

    groups = list(by_pair.values())
    n = len(groups)
    parent = list(range(n))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[rb] = ra

    pair_scores: dict[tuple[int, int], float] = {}
    candidate_edges: list[tuple[float, int, int]] = []
    for i in range(n):
        gi = groups[i]
        if is_structural_meta_predicate(gi.attribute):
            continue
        for j in range(i + 1, n):
            gj = groups[j]
            if is_structural_meta_predicate(gj.attribute):
                continue
            score, _ = key_merge_similarity(
                (gi.subject, gi.attribute),
                (gj.subject, gj.attribute),
                unit1=gi.units,
                unit2=gj.units,
            )
            if score >= threshold:
                pair_scores[(i, j)] = score
                pair_scores[(j, i)] = score
                candidate_edges.append((score, i, j))

    # Union strongest pairs first, refusing transitive merges that violate unit compatibility
    candidate_edges.sort(key=lambda t: (-t[0], t[1], t[2]))
    cluster_units: dict[int, set[str]] = {i: set(groups[i].units) for i in range(n)}
    for _score, i, j in candidate_edges:
        ri, rj = _find(i), _find(j)
        if ri == rj:
            continue
        if _units_are_incompatible(cluster_units[ri], cluster_units[rj]):
            continue
        _union(ri, rj)
        new_root = _find(ri)
        cluster_units[new_root] = cluster_units[ri] | cluster_units[rj]

    clusters: dict[int, list[KeyGroup]] = defaultdict(list)
    cluster_indices: dict[int, list[int]] = defaultdict(list)
    for idx, grp in enumerate(groups):
        root = _find(idx)
        clusters[root].append(grp)
        cluster_indices[root].append(idx)

    plan: list[tuple[KeyGroup, tuple[str, str], float]] = []
    distinct_after_keys: set[tuple[str, str]] = set()
    distinct_after_attrs: set[str] = set()

    for root, members in clusters.items():
        if len(members) == 1:
            m = members[0]
            if is_structural_meta_predicate(m.attribute):
                target = (m.subject, m.attribute)
            else:
                target_attr = normalize_attribute(m.attribute)
                clean_subj = re.sub(r"\s+", " ", m.subject.strip())
                target = (clean_subj, target_attr)
            best_sim = 1.0
        else:
            target = _pick_canonical_target(members)
            idxs = cluster_indices[root]
            best_sim = 1.0

        distinct_after_keys.add(target)
        distinct_after_attrs.add(target[1])

        for idx_in_cluster, m in zip(cluster_indices[root], members):
            if (m.subject, m.attribute) != target:
                sims = [
                    pair_scores[(idx_in_cluster, other)]
                    for other in cluster_indices[root]
                    if other != idx_in_cluster and (idx_in_cluster, other) in pair_scores
                ]
                sim = round(max(sims), 4) if sims else 1.0
                plan.append((m, target, sim))

    plan.sort(key=lambda row: (row[1][1], row[1][0], row[0].subject, row[0].attribute))
    stats = {
        "threshold": threshold,
        "total_claims": sum(g.count for g in groups),
        "distinct_keys_before": len(groups),
        "distinct_attrs_before": len({g.attribute for g in groups}),
        "distinct_keys_after": len(distinct_after_keys),
        "distinct_attrs_after": len(distinct_after_attrs),
        "keys_to_update": len(plan),
        "claims_to_update": sum(item[0].count for item in plan),
    }
    return plan, stats


def apply_merge_plan(
    session: Session,
    plan: list[tuple[KeyGroup, tuple[str, str], float]],
) -> int:
    """Persist canonical key updates while preserving original predicates in claims.raw_attribute."""
    updated = 0
    for grp, (new_subj, new_pred), _sim in plan:
        claims = session.scalars(
            select(Claim).where(
                Claim.subject == grp.subject,
                Claim.predicate == grp.attribute,
            )
        ).all()
        for cl in claims:
            if cl.raw_attribute is None:
                cl.raw_attribute = cl.predicate
            cl.subject = new_subj
            cl.predicate = new_pred
            updated += 1
    session.commit()
    return updated


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Analyze and optionally merge duplicate ledger (subject, attribute) keys."
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Write canonical keys to Postgres and preserve originals in claims.raw_attribute.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Override KEY_MERGE_MIN threshold.",
    )
    args = parser.parse_args(argv)

    with get_session() as session:
        plan, stats = compute_merge_plan(session, key_merge_min=args.threshold)
        mode = "APPLY" if args.apply else "DRY-RUN"
        print(f"=== Ledger Key Normalization ({mode}, KEY_MERGE_MIN={stats['threshold']}) ===")
        print(
            f"Distinct (subject, attribute) keys: before={stats['distinct_keys_before']} -> after={stats['distinct_keys_after']}"
        )
        print(
            f"Distinct attributes: before={stats['distinct_attrs_before']} -> after={stats['distinct_attrs_after']}"
        )
        print(
            f"Planned changes: {stats['keys_to_update']} keys covering {stats['claims_to_update']} / {stats['total_claims']} claims"
        )
        if not plan:
            print("No changes needed; ledger keys are already canonical.")
        else:
            print("\nMerge / Normalization Plan:")
            for grp, (canon_s, canon_a), sim in plan:
                print(
                    f"  - ({grp.subject!r}, {grp.attribute!r}) [{grp.count} claims, units={sorted(grp.units) or ['none']}] "
                    f"-> ({canon_s!r}, {canon_a!r}) [sim={sim:.4f}]"
                )

        if args.apply and plan:
            written = apply_merge_plan(session, plan)
            after_keys = session.execute(select(Claim.subject, Claim.predicate).distinct()).all()
            after_attrs = session.execute(select(Claim.predicate).distinct()).all()
            print(f"\nApplied updates to {written} claim row(s) (original predicate stored in claims.raw_attribute).")
            print(f"Verified DB after apply: distinct_keys={len(after_keys)}, distinct_attributes={len(after_attrs)}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
