"""Add nullable raw_attribute column to claims to preserve original LLM predicates.

Revision ID: 0004_claims_raw_attribute
Revises: 0003_critic_runs
Create Date: 2026-12-08
"""

from __future__ import annotations

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0004_claims_raw_attribute"
down_revision: Union[str, None] = "0003_critic_runs"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column(
        "claims",
        sa.Column("raw_attribute", sa.String(length=256), nullable=True),
    )


def downgrade() -> None:
    op.drop_column("claims", "raw_attribute")
