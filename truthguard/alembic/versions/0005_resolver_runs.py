"""Add resolver_runs audit table.

Revision ID: 0005_resolver_runs
Revises: 0004_claims_raw_attribute
Create Date: 2026-12-09
"""

from __future__ import annotations

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0005_resolver_runs"
down_revision: Union[str, None] = "0004_claims_raw_attribute"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "resolver_runs",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("question", sa.Text(), nullable=False),
        sa.Column("as_of", sa.Date(), nullable=True),
        sa.Column("asker_scope", sa.Text(), nullable=True),
        sa.Column("overall_status", sa.String(length=32), nullable=False),
        sa.Column("report", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_resolver_runs_created_at", "resolver_runs", ["created_at"], unique=False)


def downgrade() -> None:
    op.drop_index("ix_resolver_runs_created_at", table_name="resolver_runs")
    op.drop_table("resolver_runs")
