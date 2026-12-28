"""Create or update the database's tables from Python (what ``uv run alembic upgrade head`` does)."""

from __future__ import annotations

from alembic import command
from alembic.config import Config
from alembic.runtime.migration import MigrationContext
from sqlalchemy.engine import Engine

from research_core.data.db.engine import create_database, get_engine, make_engine
from research_core.settings import REPO_ROOT, DatabaseSettings


def upgrade_to_latest(engine: Engine | None = None) -> str:
    """Apply every migration not yet applied (to ``engine``, else the configured database); returns its revision."""
    config = Config(str(REPO_ROOT / "alembic.ini"))
    config.attributes["configure_logger"] = False  # keep the caller's logging (a notebook's, say)
    target = engine or get_engine()
    with target.begin() as conn:
        config.attributes["connection"] = conn
        command.upgrade(config, "head")
    return str(current_revision(target))


def current_revision(engine: Engine) -> str | None:
    """The migration the database is at; None when it has no tables yet."""
    with engine.connect() as conn:
        return MigrationContext.configure(conn).get_current_revision()


def open_or_create(db: DatabaseSettings) -> Engine:
    """The database ``db`` names, ready to load into: made on a local server when missing, its tables when it has none.

    One that has tables is never migrated here (that is a person's decision): of another version, it is refused.
    """
    if db.location == "local":
        create_database(db)
    engine = make_engine(db)
    if current_revision(engine) is None:
        upgrade_to_latest(engine)
    require_latest(engine)
    return engine


class WrongRevisionError(RuntimeError):
    """The database's tables are not the ones this code reads."""


def require_latest(engine: Engine) -> None:
    """Refuse a database whose tables are older or newer than the code (a backup given with other source code).

    Said once at the start, in words, instead of as an SQL error about a column somewhere later.
    """
    found, wanted = current_revision(engine), head_revision()
    if found is None:
        raise WrongRevisionError(
            "the database has no tables yet: restore a backup into it (README, Quick start), or start one from "
            "nothing with `uv run eqr build`"
        )
    if found != wanted:
        raise WrongRevisionError(
            f"the database is at version {found} and this source code at {wanted}. If the database is the older one, "
            "bring it up to date with `uv run alembic upgrade head`; if the code is, take the newer code"
        )


def head_revision() -> str:
    """The newest migration's revision (what ``upgrade_to_latest`` brings a database to)."""
    from alembic.script import ScriptDirectory  # noqa: PLC0415

    head = ScriptDirectory.from_config(Config(str(REPO_ROOT / "alembic.ini"))).get_current_head()
    return str(head)
