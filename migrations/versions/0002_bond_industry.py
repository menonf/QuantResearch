"""Each bond's own industry: the provider's four industry levels on ``fixed_income.bond_analytics``.

ICE classifies every bond, and an issuer's bonds may sit in different industries (a financing subsidiary's, a bond that
came with an acquisition). Until now only the issuer's levels were kept (``fixed_income.issuer_classification``, those
of its largest bond), so a model that groups bonds by industry saw a few bonds a month in their issuer's industry
instead of their own. The columns start empty: ``fir reload-ice`` reads the files already loaded again, from the raw
zone, and fills them.

Revision ID: 0002
Revises: 0001
Create Date: 2026-12-11
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0002"
down_revision: str | None = "0001"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

COLUMNS = (("sector", 64), ("industry_group", 96), ("industry", 96), ("sub_industry", 128))


def upgrade() -> None:
    for name, length in COLUMNS:
        op.add_column(
            "bond_analytics", sa.Column(name, sa.Unicode(length=length), nullable=True), schema="fixed_income"
        )


def downgrade() -> None:
    for name, _ in reversed(COLUMNS):
        op.drop_column("bond_analytics", name, schema="fixed_income")
