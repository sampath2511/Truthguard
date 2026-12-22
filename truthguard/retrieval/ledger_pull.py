"""Deterministic ledger pull returning all claims on given keys and bidirectional links."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Optional
from uuid import UUID

from sqlalchemy import func, or_, select, tuple_
from sqlalchemy.orm import Session, aliased

from truthguard.ledger.db import get_session
from truthguard.ledger.models import Claim, Document, SupersessionLink
from truthguard.retrieval.query_analysis import expand_canonical_keys


@dataclass
class PulledClaimRecord:
    """A Claim row paired with its parent Document metadata."""

    claim: Claim
    doc_title: str
    doc_issue_date: Optional[date]
    doc_effective_date: Optional[date] = None
    doc_type: Optional[str] = None


@dataclass
class PulledLinkRecord:
    """A SupersessionLink paired with both claims and their document titles."""

    link: SupersessionLink
    new_claim: Claim
    old_claim: Claim
    new_doc_title: str
    old_doc_title: str


@dataclass
class LedgerPullResult:
    """Full ledger pull output for downstream retrieval and Critic verification."""

    claims: list[PulledClaimRecord]
    links: list[PulledLinkRecord]
    linked_claims: list[PulledClaimRecord]


def _run_ledger_pull(
    session: Session,
    keys: list[tuple[str, str]],
    as_of: Optional[date] = None,
    include_inactive: bool = True,
    expand_canonical: bool = True,
) -> LedgerPullResult:
    """Execute ledger pull inside an active SQLAlchemy Session."""
    if not keys:
        return LedgerPullResult(claims=[], links=[], linked_claims=[])

    target_keys = list(keys)
    if expand_canonical:
        all_db_keys = [
            (str(r[0]), str(r[1]))
            for r in session.execute(select(Claim.subject, Claim.predicate).distinct()).all()
        ]
        target_keys = expand_canonical_keys(target_keys, all_db_keys)

    norm_keys = list({(s.strip().lower(), a.strip().lower()) for s, a in target_keys})
    stmt = (
        select(
            Claim,
            Document.title,
            Document.issue_date,
            Document.effective_date,
            Document.doc_type,
        )
        .join(Document, Claim.doc_id == Document.doc_id)
        .where(tuple_(func.lower(Claim.subject), func.lower(Claim.predicate)).in_(norm_keys))
    )

    if not include_inactive:
        stmt = stmt.where(Claim.status == "approved")
        if as_of is not None:
            stmt = stmt.where(
                or_(Claim.effective_from.is_(None), Claim.effective_from <= as_of)
            ).where(or_(Claim.effective_to.is_(None), Claim.effective_to >= as_of))

    stmt = stmt.order_by(Claim.authority_tier.asc().nulls_last(), Claim.created_at.desc())
    rows = session.execute(stmt).all()

    pulled = [
        PulledClaimRecord(
            claim=cl,
            doc_title=d_title,
            doc_issue_date=d_issue,
            doc_effective_date=d_eff,
            doc_type=d_type,
        )
        for cl, d_title, d_issue, d_eff, d_type in rows
    ]
    pulled_ids: set[UUID] = {rec.claim.claim_id for rec in pulled}
    if not pulled_ids:
        return LedgerPullResult(claims=[], links=[], linked_claims=[])

    links, linked_claims = pull_links_for_claim_ids(session, pulled_ids)
    return LedgerPullResult(claims=pulled, links=links, linked_claims=linked_claims)


def pull_links_for_claim_ids(
    session: Session, claim_ids: set[UUID]
) -> tuple[list[PulledLinkRecord], list[PulledClaimRecord]]:
    """Fetch all supersession/conflict links touching `claim_ids` in either direction."""
    if not claim_ids:
        return [], []

    c_new = aliased(Claim)
    c_old = aliased(Claim)
    d_new = aliased(Document)
    d_old = aliased(Document)

    link_stmt = (
        select(SupersessionLink, c_new, c_old, d_new, d_old)
        .join(c_new, SupersessionLink.new_claim_id == c_new.claim_id)
        .join(c_old, SupersessionLink.old_claim_id == c_old.claim_id)
        .join(d_new, c_new.doc_id == d_new.doc_id)
        .join(d_old, c_old.doc_id == d_old.doc_id)
        .where(
            or_(
                SupersessionLink.new_claim_id.in_(claim_ids),
                SupersessionLink.old_claim_id.in_(claim_ids),
            )
        )
    )
    link_rows = session.execute(link_stmt).all()

    links: list[PulledLinkRecord] = []
    linked_map: dict[UUID, PulledClaimRecord] = {}
    for lnk, nc, oc, nd, od in link_rows:
        links.append(
            PulledLinkRecord(
                link=lnk,
                new_claim=nc,
                old_claim=oc,
                new_doc_title=nd.title,
                old_doc_title=od.title,
            )
        )
        if nc.claim_id not in claim_ids:
            linked_map[nc.claim_id] = PulledClaimRecord(
                claim=nc,
                doc_title=nd.title,
                doc_issue_date=nd.issue_date,
                doc_effective_date=nd.effective_date,
                doc_type=nd.doc_type,
            )
        if oc.claim_id not in claim_ids:
            linked_map[oc.claim_id] = PulledClaimRecord(
                claim=oc,
                doc_title=od.title,
                doc_issue_date=od.issue_date,
                doc_effective_date=od.effective_date,
                doc_type=od.doc_type,
            )

    return links, list(linked_map.values())


def ledger_pull(
    keys: list[tuple[str, str]],
    as_of: Optional[date] = None,
    include_inactive: bool = True,
    session: Session | None = None,
    expand_canonical: bool = True,
) -> LedgerPullResult:
    """Return every claim on the given (subject, attribute) keys plus bidirectional links."""
    if session is not None:
        return _run_ledger_pull(
            session,
            keys,
            as_of=as_of,
            include_inactive=include_inactive,
            expand_canonical=expand_canonical,
        )
    with get_session() as owned:
        return _run_ledger_pull(
            owned,
            keys,
            as_of=as_of,
            include_inactive=include_inactive,
            expand_canonical=expand_canonical,
        )
