"""The raw files themselves in the database: ``ingest.raw_file``, one row per batch kept there.

``ingest.batch`` names each vendor answer and where its file lies in the raw zone, a folder on one computer. A database
handed to someone else (a backup, the shared Azure one) came without the files, so what reads them back - India's
refresh, the replay of NSE's index changes, a mapping fixed later - failed. The table holds the files whose loss would
cost something; the SEC's, 13 GB and free to download again, stay in the raw zone only
(``research_core.data.raw_store.FILE_ONLY_VENDORS``). It starts empty: ``eqr store-raw`` fills it from the raw zone.

Revision ID: 0004
Revises: 0003
Create Date: 2026-12-26
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0004"
down_revision: str | None = "0003"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "raw_file",
        sa.Column("batch_id", sa.Integer(), autoincrement=False, nullable=False),
        sa.Column("content", sa.LargeBinary(), nullable=False),
        sa.ForeignKeyConstraint(["batch_id"], ["ingest.batch.batch_id"], name=op.f("fk_raw_file_batch_id_batch")),
        sa.PrimaryKeyConstraint("batch_id", name=op.f("pk_raw_file")),
        schema="ingest",
    )


def downgrade() -> None:
    op.drop_table("raw_file", schema="ingest")
