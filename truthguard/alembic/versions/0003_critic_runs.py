"""Add critic_runs audit table.

Revision ID: 0003_critic_runs
Revises: 0002_chunks_and_claim_fields
Create Date: 2026-12-08
"""

from __future__ import annotations

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0003_critic_runs"
down_revision: Union[str, None] = "0002_chunks_and_claim_fields"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "critic_runs",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("question", sa.Text(), nullable=False),
        sa.Column("as_of", sa.Date(), nullable=True),
        sa.Column("asker_scope", sa.Text(), nullable=True),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("rounds", sa.Integer(), nullable=False, server_default=sa.text("1")),
        sa.Column("llm_calls", sa.Integer(), nullable=False, server_default=sa.text("0")),
        sa.Column("report", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("final_draft", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_critic_runs_created_at", "critic_runs", ["created_at"], unique=False)


def downgrade() -> None:
    op.drop_index("ix_critic_runs_created_at", table_name="critic_runs")
    op.drop_table("critic_runs")
