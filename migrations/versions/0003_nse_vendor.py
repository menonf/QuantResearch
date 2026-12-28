"""Vendor ``nse``: NSE Indices' own index constituent files (the Nifty 500's changes and month-end lists).

LSEG answers no Indian index membership, so the India 500 is derived by our rule (vendor ``repository``). NSE
Indices publishes the Nifty 500's history itself - a file of every inclusion and exclusion from 1998 to 2020, monthly
constituent lists from 2013 to 2022, press releases for each change since, and the current list - and those files,
landed in the raw zone, give a second India universe: the index as NSE ran it. A vendor is a row of ``core.vendor``
with a fixed id, the same in every database, so it is added here.

Revision ID: 0003
Revises: 0002
Create Date: 2026-12-24
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0003"
down_revision: str | None = "0002"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

NSE = {"vendor_id": 12, "vendor_code": "nse", "name": "NSE Indices (index constituent files)"}


def upgrade() -> None:
    vendor = sa.table(
        "vendor",
        sa.column("vendor_id", sa.SmallInteger),
        sa.column("vendor_code", sa.Unicode),
        sa.column("name", sa.Unicode),
        schema="core",
    )
    op.bulk_insert(vendor, [NSE])


def downgrade() -> None:
    op.execute(sa.text("DELETE FROM core.vendor WHERE vendor_id = :v").bindparams(v=NSE["vendor_id"]))
