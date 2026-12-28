"""A database built by the migrations is exactly the code's tables, with the reference rows every database holds."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
import sqlalchemy as sa
from alembic.autogenerate import compare_metadata
from alembic.runtime.migration import MigrationContext
from conftest import scratch_database

from research_core.data.db import schema
from research_core.data.db.engine import connection_url
from research_core.data.db.migrate import (
    WrongRevisionError,
    current_revision,
    head_revision,
    open_or_create,
    require_latest,
)
from research_core.settings import get_settings

pytestmark = pytest.mark.integration


def test_the_migrated_database_is_laid_out_as_the_code_is(tmp_path: Path) -> None:
    with scratch_database("equity_research_test_migrations", tmp_path) as engine, engine.connect() as conn:
        schemas = schema.all_schemas()
        context = MigrationContext.configure(
            conn,
            opts={
                "include_schemas": True,
                "compare_type": True,
                "include_name": lambda name, kind, _: name in schemas if kind == "schema" else True,
            },
        )
        assert compare_metadata(context, schema.metadata) == []

        def rows(sql: str) -> list[tuple[object, ...]]:
            return [tuple(r) for r in conn.execute(sa.text(sql)).all()]

        assert rows("SELECT asset_class FROM core.asset_class ORDER BY 1") == [
            (a,) for a in schema.load_asset_classes()
        ]
        assert rows("SELECT vendor_id, vendor_code FROM core.vendor ORDER BY 1") == sorted(
            (vid, code) for code, (vid, _) in schema.VENDORS.items()
        )
        # every instrument type belongs to a registered asset class, or to all of them (NULL)
        owners = {r[0] for r in rows("SELECT DISTINCT asset_class FROM core.instrument_type")}
        assert owners <= {None, *schema.load_asset_classes()}
        assert rows("SELECT instrument_type FROM core.instrument_type WHERE instrument_type IN ('bond', 'equity')")
        assert rows("SELECT id_type FROM core.id_type WHERE id_type IN ('ISIN', 'ICE', 'CIK')")


def test_a_database_of_another_version_is_refused_in_words(tmp_path: Path) -> None:
    with scratch_database("equity_research_test_migrations", tmp_path) as engine:
        require_latest(engine)  # just migrated
        with engine.begin() as conn:
            conn.execute(sa.text("UPDATE dbo.alembic_version SET version_num = '0001'"))
        with pytest.raises(WrongRevisionError, match=f"at version 0001 and this source code at {head_revision()}"):
            require_latest(engine)
        with engine.begin() as conn:
            conn.execute(sa.text("DELETE FROM dbo.alembic_version"))
        with pytest.raises(WrongRevisionError, match="restore a backup"):
            require_latest(engine)


def test_a_database_is_started_from_nothing_and_never_migrated_behind_a_persons_back(tmp_path: Path) -> None:
    with scratch_database("equity_research_test_migrations", tmp_path) as engine:
        db = get_settings().database
        engine.dispose()
        master = sa.create_engine(connection_url(replace(db, name="master")), isolation_level="AUTOCOMMIT")
        with master.connect() as conn:  # as on a server that never had it
            conn.execute(sa.text(f"ALTER DATABASE [{db.name}] SET SINGLE_USER WITH ROLLBACK IMMEDIATE"))
            conn.execute(sa.text(f"DROP DATABASE [{db.name}]"))
        master.dispose()

        made = open_or_create(db)  # what `eqr create-database` and `eqr build` do
        assert current_revision(made) == head_revision()
        with made.begin() as conn:
            assert conn.execute(sa.text("SELECT COUNT(*) FROM core.vendor")).scalar_one() > 0
            conn.execute(sa.text("UPDATE dbo.alembic_version SET version_num = '0001'"))
        with pytest.raises(WrongRevisionError):
            open_or_create(db)  # an older one: said, not changed
        assert current_revision(made) == "0001"
        made.dispose()
