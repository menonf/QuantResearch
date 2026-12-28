r"""Configuration: environment variables, then the file ``.env``, then the OS keyring; never stored in the repository.

``.env`` lies at the repository's root (copy ``.env.example``) and is read here, so a notebook, a terminal and a test
see the same settings; a variable already set in the environment wins over it. It holds no secrets: those belong in
the keyring.

| Setting | Environment variable | Keyring key (service ``equity_research``) | Default |
|---|---|---|---|
| which server: the shared one or a local copy | ``EQR_DB_TARGET`` (``azure`` / ``local``) | - | ``azure`` |
| the shared (Azure) server | - | ``db_server`` | - |
| the local server | ``EQR_DB_LOCAL_SERVER`` | ``local_db_server`` | ``localhost\SQLEXPRESS`` |
| a server named outright (overrides the target) | ``EQR_DB_SERVER`` | - | - |
| database name | ``EQR_DB_NAME`` | ``db_name`` (Azure only) | ``quant_research`` |
| database user / password | ``EQR_DB_USER`` / ``EQR_DB_PASSWORD`` | ``db_user`` / ``db_password`` (Azure only) | - |
| ODBC driver | ``EQR_ODBC_DRIVER`` | - | ``ODBC Driver 18 for SQL Server`` |
| data folder (raw zone, cache) | ``EQR_DATA_DIR`` | - | ``<repository>/data/<azure or local>/<database name>`` |
| SEC contact (User-Agent) | ``EQR_SEC_USER_AGENT`` | ``sec_user_agent`` | - |
| Tiingo API key | ``EQR_TIINGO_API_KEY`` | ``tiingo_api_key`` | - |
| SimFin API key | ``EQR_SIMFIN_API_KEY`` | ``simfin_api_key`` | - |
| start of the research hold-out | ``EQR_HOLDOUT_START`` | - | ``2025-01-01`` |

The target picks the server and the name stays the same (``quant_research`` on both), so one setting switches between
the shared database and its local copy. The keyring holds the shared database's login, never a local one's: a local
server - the target ``local``, or any server named by ``EQR_DB_SERVER`` (the integration tests' scratch server) -
takes its name, user and password from the environment only, and no user means Windows authentication. Vendor API
keys belong to the person, not to a database, so they come from the keyring whichever database is used.

Each database has its own data folder by default, named after where it is and its name: the raw zone holds the files
its ``ingest.batch`` rows point to, and the cache mirrors that database only - two databases never share either, even
the shared database and its local copy, which share a name.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import keyring
from dotenv import load_dotenv

KEYRING_SERVICE = "equity_research"
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATABASE = "quant_research"
DEFAULT_LOCAL_SERVER = r"localhost\SQLEXPRESS"  # where SQL Server Express installs itself
DEFAULT_DRIVER = "ODBC Driver 18 for SQL Server"
TARGETS = ("azure", "local")
AZURE_SUFFIX = ".database.windows.net"

load_dotenv(REPO_ROOT / ".env")  # fills only what the environment does not set


def setting(env: str, key: str | None = None, default: str | None = None) -> str | None:
    """The environment variable ``env`` (the ``.env`` file's included), else the keyring's ``key``, else ``default``."""
    value = os.environ.get(env)
    if value:
        return value
    if key is not None:
        stored = keyring.get_password(KEYRING_SERVICE, key)
        if stored:
            return str(stored)
    return default


class SettingMissingError(RuntimeError):
    """A required setting is in neither the environment nor the keyring."""


@dataclass(frozen=True)
class DatabaseSettings:
    """Connection settings for the system of record (Azure SQL / SQL Server)."""

    server: str
    name: str
    user: str | None
    password: str | None
    driver: str

    @property
    def uses_sql_auth(self) -> bool:
        """True when a user and password are configured (Azure SQL); else Windows authentication."""
        return bool(self.user and self.password)

    @property
    def location(self) -> str:
        """``azure`` for an Azure SQL server, else ``local``: the first level of the database's data folder."""
        return "azure" if self.server.lower().rstrip(".").endswith(AZURE_SUFFIX) else "local"


@dataclass(frozen=True)
class Settings:
    """All settings of one process."""

    database: DatabaseSettings
    data_dir: Path
    sec_user_agent: str | None
    holdout_start: str = "2025-01-01"

    @property
    def raw_dir(self) -> Path:
        """The raw zone: immutable vendor responses."""
        return self.data_dir / "raw"

    @property
    def cache_dir(self) -> Path:
        """The local research caches (Parquet / DuckDB): one folder per asset class, ``cache/<asset class>``."""
        return self.data_dir / "cache"


def _required(env: str, key: str, what: str) -> str:
    value = setting(env, key)
    if not value:
        raise SettingMissingError(
            f"{what} is not configured: set {env} or keyring.set_password({KEYRING_SERVICE!r}, {key!r}, ...)"
        )
    return value


def data_dir_of(database: DatabaseSettings) -> Path:
    """A database's own data folder, ``data/<azure or local>/<name>``: a local copy never shares the shared one's."""
    return REPO_ROOT / "data" / database.location / database.name


def _database() -> DatabaseSettings:
    """The database the settings name: a server named outright, else the target's (see the module docstring)."""
    driver = setting("EQR_ODBC_DRIVER", default=DEFAULT_DRIVER) or DEFAULT_DRIVER
    target = (setting("EQR_DB_TARGET") or "azure").strip().lower()
    if target not in TARGETS:
        raise SettingMissingError(f"EQR_DB_TARGET is {target!r}: it must be one of {', '.join(TARGETS)}")
    server = setting("EQR_DB_SERVER")
    if not server and target == "local":
        server = setting("EQR_DB_LOCAL_SERVER", "local_db_server", DEFAULT_LOCAL_SERVER)
    if server:
        # credentials belong to their server: a local one (a copy, a fresh database) never picks up the keyring's
        # login for the shared one - without EQR_DB_USER it uses Windows authentication
        return DatabaseSettings(
            server=server,
            name=setting("EQR_DB_NAME", default=DEFAULT_DATABASE) or DEFAULT_DATABASE,
            user=setting("EQR_DB_USER"),
            password=setting("EQR_DB_PASSWORD"),
            driver=driver,
        )
    shared = setting("EQR_DB_SERVER", "db_server")
    if not shared:
        raise SettingMissingError(
            "no database is chosen. For the one on this computer, copy .env.example to .env in the repository's folder "
            f"(README, Quick start); for the shared one, store its address: uv run keyring set {KEYRING_SERVICE} "
            "db_server - or name any server in EQR_DB_SERVER"
        )
    return DatabaseSettings(
        server=shared,
        name=setting("EQR_DB_NAME", "db_name", DEFAULT_DATABASE) or DEFAULT_DATABASE,
        user=setting("EQR_DB_USER", "db_user"),
        password=setting("EQR_DB_PASSWORD", "db_password"),
        driver=driver,
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """The process settings (read once)."""
    database = _database()
    return Settings(
        database=database,
        data_dir=Path(setting("EQR_DATA_DIR") or data_dir_of(database)),
        sec_user_agent=setting("EQR_SEC_USER_AGENT", "sec_user_agent"),
        holdout_start=setting("EQR_HOLDOUT_START", default="2025-01-01") or "2025-01-01",
    )


def api_key(vendor: str) -> str:
    """A vendor's API key, or :class:`SettingMissingError` saying where to put it (never printed, never in a URL)."""
    return _required(f"EQR_{vendor.upper()}_API_KEY", f"{vendor}_api_key", f"the {vendor} API key")
