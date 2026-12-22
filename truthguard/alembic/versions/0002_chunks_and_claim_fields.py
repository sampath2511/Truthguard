"""Add chunks table and ledger alignment columns to claims.

Revision ID: 0002_chunks_and_claim_fields
Revises: 0001_initial
Create Date: 2026-12-07
"""

from __future__ import annotations

from datetime import date
from typing import Any, Optional, Sequence, Union

import dateparser
import sqlalchemy as sa
from alembic import op
from pgvector.sqlalchemy import Vector
from sqlalchemy.dialects import postgresql

from truthguard.ledger.models import authority_tier_for_doc_type

revision: str = "0002_chunks_and_claim_fields"
down_revision: Union[str, None] = "0001_initial"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def _parse_qual_date(val: Any) -> Optional[date]:
    """Parse a date string or date object cleanly, returning None if unparseable."""
    if val is None or val == "":
        return None
    if isinstance(val, date):
        return val
    parsed = dateparser.parse(str(val))
    return parsed.date() if parsed is not None else None


def upgrade() -> None:
    op.create_table(
        "chunks",
        sa.Column("chunk_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("doc_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("text", sa.Text(), nullable=False),
        sa.Column("start_char", sa.Integer(), nullable=False),
        sa.Column("end_char", sa.Integer(), nullable=False),
        sa.Column("page", sa.Integer(), nullable=False, server_default=sa.text("1")),
        sa.Column("section_title", sa.String(length=512), nullable=True),
        sa.Column("embedding", Vector(384), nullable=True),
        sa.Column(
            "tsv",
            postgresql.TSVECTOR(),
            sa.Computed(
                "to_tsvector('english', coalesce(text, '') || ' ' || coalesce(section_title, ''))",
                persisted=True,
            ),
            nullable=True,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(["doc_id"], ["documents.doc_id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("chunk_id"),
    )
    op.create_index("ix_chunks_doc_id", "chunks", ["doc_id"], unique=False)
    op.create_index(
        "ix_chunks_tsv_gin", "chunks", ["tsv"], unique=False, postgresql_using="gin"
    )
    op.create_index(
        "ix_chunks_embedding_hnsw",
        "chunks",
        ["embedding"],
        unique=False,
        postgresql_using="hnsw",
        postgresql_with={"m": 16, "ef_construction": 64},
        postgresql_ops={"embedding": "vector_cosine_ops"},
    )

    op.add_column(
        "claims",
        sa.Column("chunk_id", postgresql.UUID(as_uuid=True), nullable=True),
    )
    op.add_column("claims", sa.Column("unit", sa.Text(), nullable=True))
    op.add_column("claims", sa.Column("scope", sa.Text(), nullable=True))
    op.add_column("claims", sa.Column("effective_from", sa.Date(), nullable=True))
    op.add_column("claims", sa.Column("effective_to", sa.Date(), nullable=True))
    op.add_column("claims", sa.Column("authority_tier", sa.SmallInteger(), nullable=True))
    op.add_column(
        "claims",
        sa.Column(
            "status",
            sa.String(length=32),
            nullable=False,
            server_default=sa.text("'approved'"),
        ),
    )
    op.add_column(
        "claims",
        sa.Column(
            "review_state",
            sa.String(length=32),
            nullable=False,
            server_default=sa.text("'auto_accepted'"),
        ),
    )
    op.create_foreign_key(
        "fk_claims_chunk_id_chunks",
        "claims",
        "chunks",
        ["chunk_id"],
        ["chunk_id"],
        ondelete="SET NULL",
    )
    op.create_index("ix_claims_chunk_id", "claims", ["chunk_id"], unique=False)
    op.create_index("ix_claims_status", "claims", ["status"], unique=False)

    # Backfill existing claims rows from qualifiers and parent document metadata
    conn = op.get_bind()
    rows = conn.execute(
        sa.text(
            """
            SELECT c.claim_id, c.qualifiers, c.needs_review, d.doc_type, d.effective_date
            FROM claims c
            JOIN documents d ON c.doc_id = d.doc_id
            """
        )
    ).mappings().all()

    for row in rows:
        quals = row["qualifiers"] or {}
        eff_from = _parse_qual_date(quals.get("effective_from")) or row["effective_date"]
        eff_to = _parse_qual_date(quals.get("effective_to"))
        scope_val = quals.get("applies_to")
        if scope_val is not None:
            scope_val = str(scope_val).strip() or None
        tier = authority_tier_for_doc_type(row["doc_type"])
        rev_state = "pending" if row["needs_review"] else "auto_accepted"

        conn.execute(
            sa.text(
                """
                UPDATE claims
                SET effective_from = :eff_from,
                    effective_to = :eff_to,
                    scope = :scope_val,
                    authority_tier = :tier,
                    review_state = :rev_state
                WHERE claim_id = :claim_id
                """
            ),
            {
                "claim_id": row["claim_id"],
                "eff_from": eff_from,
                "eff_to": eff_to,
                "scope_val": scope_val,
                "tier": tier,
                "rev_state": rev_state,
            },
        )


def downgrade() -> None:
    op.drop_index("ix_claims_status", table_name="claims")
    op.drop_index("ix_claims_chunk_id", table_name="claims")
    op.drop_constraint("fk_claims_chunk_id_chunks", "claims", type_="foreignkey")
    op.drop_column("claims", "review_state")
    op.drop_column("claims", "status")
    op.drop_column("claims", "authority_tier")
    op.drop_column("claims", "effective_to")
    op.drop_column("claims", "effective_from")
    op.drop_column("claims", "scope")
    op.drop_column("claims", "unit")
    op.drop_column("claims", "chunk_id")

    op.drop_index(
        "ix_chunks_embedding_hnsw", table_name="chunks", postgresql_using="hnsw"
    )
    op.drop_index("ix_chunks_tsv_gin", table_name="chunks", postgresql_using="gin")
    op.drop_index("ix_chunks_doc_id", table_name="chunks")
    op.drop_table("chunks")
