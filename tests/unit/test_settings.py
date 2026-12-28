import re
import tomllib
from itertools import chain
from pathlib import Path

import pytest

from equity_research import preferences
from research_core import settings


def test_settings_come_from_the_environment(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(
        settings,
        "setting",
        lambda env, key=None, default=None: {
            "EQR_DB_SERVER": "srv.database.windows.net",
            "EQR_DB_USER": "u",
            "EQR_DB_PASSWORD": "p",
            "EQR_DATA_DIR": str(tmp_path),
        }.get(env, default),
    )
    settings.get_settings.cache_clear()
    s = settings.get_settings()
    assert s.database.server == "srv.database.windows.net"
    assert s.database.name == "quant_research"
    assert s.database.uses_sql_auth
    assert s.raw_dir == tmp_path / "raw"
    settings.get_settings.cache_clear()


def test_a_missing_server_is_a_clear_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "setting", lambda env, key=None, default=None: default)
    settings.get_settings.cache_clear()
    with pytest.raises(settings.SettingMissingError, match="EQR_DB_SERVER"):
        settings.get_settings()
    settings.get_settings.cache_clear()


def test_a_server_from_the_environment_never_takes_the_keyring_login(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("EQR_DB_USER", "EQR_DB_PASSWORD", "EQR_DB_NAME", "EQR_DATA_DIR"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("EQR_DB_SERVER", r"PC\SQLEXPRESS")
    monkeypatch.setenv("EQR_DB_NAME", "fresh")
    monkeypatch.setattr("research_core.settings.keyring.get_password", lambda service, key: "from-keyring")
    settings.get_settings.cache_clear()
    db = settings.get_settings().database
    assert (db.server, db.name, db.user, db.password) == (r"PC\SQLEXPRESS", "fresh", None, None)
    assert not db.uses_sql_auth  # Windows authentication
    assert (
        settings.get_settings().data_dir == settings.REPO_ROOT / "data" / "local" / "fresh"
    )  # its own raw zone, cache
    settings.get_settings.cache_clear()


def _clean(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("EQR_DB_SERVER", "EQR_DB_LOCAL_SERVER", "EQR_DB_TARGET", "EQR_DB_USER", "EQR_DB_PASSWORD"):
        monkeypatch.delenv(name, raising=False)
    for name in ("EQR_DB_NAME", "EQR_DATA_DIR", "EQR_ODBC_DRIVER"):
        monkeypatch.delenv(name, raising=False)
    keyring = {
        "db_server": "shared.database.windows.net",
        "db_name": "quant_research",
        "db_user": "azure-user",
        "db_password": "azure-secret",
        "local_db_server": r"PC\SQLEXPRESS",
    }
    monkeypatch.setattr("research_core.settings.keyring.get_password", lambda service, key: keyring.get(key))
    settings.get_settings.cache_clear()


def test_the_target_switches_between_the_shared_database_and_its_local_copy(monkeypatch: pytest.MonkeyPatch) -> None:
    _clean(monkeypatch)
    azure = settings.get_settings()  # no target: the shared database, its login from the keyring
    assert (azure.database.server, azure.database.name) == ("shared.database.windows.net", "quant_research")
    assert azure.database.uses_sql_auth
    assert azure.data_dir == settings.REPO_ROOT / "data" / "azure" / "quant_research"

    monkeypatch.setenv("EQR_DB_TARGET", "local")
    settings.get_settings.cache_clear()
    local = settings.get_settings()  # the same name on the local server, Windows authentication
    assert (local.database.server, local.database.name) == (r"PC\SQLEXPRESS", "quant_research")
    assert (local.database.user, local.database.password) == (None, None)  # never the shared database's login
    assert local.data_dir == settings.REPO_ROOT / "data" / "local" / "quant_research"  # never the shared one's folder

    monkeypatch.setenv("EQR_DB_LOCAL_SERVER", "OTHER-PC")
    monkeypatch.setenv("EQR_DB_NAME", "quant_research_in_trial")
    settings.get_settings.cache_clear()
    assert settings.get_settings().database.server == "OTHER-PC"  # the environment before the keyring
    assert settings.get_settings().database.name == "quant_research_in_trial"
    settings.get_settings.cache_clear()


def test_a_server_named_outright_overrides_the_target(monkeypatch: pytest.MonkeyPatch) -> None:
    _clean(monkeypatch)
    monkeypatch.setenv("EQR_DB_TARGET", "azure")
    monkeypatch.setenv("EQR_DB_SERVER", r"GATE\SQLEXPRESS")
    monkeypatch.setenv("EQR_DB_NAME", "quant_research_gate")
    db = settings.get_settings().database
    assert (db.server, db.name, db.user) == (r"GATE\SQLEXPRESS", "quant_research_gate", None)
    settings.get_settings.cache_clear()


def test_an_unknown_target_is_a_clear_error(monkeypatch: pytest.MonkeyPatch) -> None:
    _clean(monkeypatch)
    monkeypatch.setenv("EQR_DB_TARGET", "cloud")
    with pytest.raises(settings.SettingMissingError, match="azure, local"):
        settings.get_settings()
    settings.get_settings.cache_clear()


def test_a_database_is_located_by_its_server() -> None:
    def where(server: str) -> str:
        return settings.DatabaseSettings(server, "quant_research", None, None, "driver").location

    assert where("shared-server.database.windows.net") == "azure"
    assert where("SHARED-SERVER.DATABASE.WINDOWS.NET") == "azure"
    assert where(r"SOMEPC\SQLEXPRESS") == "local"
    assert where("localhost") == "local"


def test_vendor_preferences_default_and_can_be_overridden(monkeypatch: pytest.MonkeyPatch) -> None:
    preferences.vendor_preferences.cache_clear()
    prefs = preferences.vendor_preferences()
    assert prefs.prices == ("refinitiv",)
    assert prefs.fundamentals == ("sec", "refinitiv")  # LSEG's accounts only before the SEC's begin
    monkeypatch.setenv("EQR_PRICE_VENDORS", "norgate, refinitiv")
    preferences.vendor_preferences.cache_clear()
    assert preferences.vendor_preferences().prices == ("norgate", "refinitiv")
    preferences.vendor_preferences.cache_clear()


def test_a_new_computer_needs_only_the_target(monkeypatch: pytest.MonkeyPatch) -> None:
    _clean(monkeypatch)
    monkeypatch.setattr("research_core.settings.keyring.get_password", lambda service, key: None)  # nothing stored
    with pytest.raises(settings.SettingMissingError, match=r"copy \.env\.example to \.env"):
        settings.get_settings()
    monkeypatch.setenv("EQR_DB_TARGET", "local")
    settings.get_settings.cache_clear()
    database = settings.get_settings().database  # where SQL Server Express installs itself, Windows authentication
    assert (database.server, database.name) == (r"localhost\SQLEXPRESS", "quant_research")
    assert not database.uses_sql_auth
    settings.get_settings.cache_clear()


def test_the_example_settings_choose_the_local_database() -> None:
    from dotenv import dotenv_values  # noqa: PLC0415

    assert dotenv_values(settings.REPO_ROOT / ".env.example") == {"EQR_DB_TARGET": "local"}  # the rest is commented out


def test_the_pip_requirements_are_the_locked_versions() -> None:
    """``requirements.txt`` is exported from ``uv.lock`` by hand: forgotten, a pip user misses a package."""
    root = settings.REPO_ROOT
    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    needed = [*project["project"]["dependencies"], *chain.from_iterable(project["dependency-groups"].values())]
    wanted = {re.split(r"[><=\[ ]", d)[0].lower() for d in needed}
    locked = {p["name"]: p["version"] for p in tomllib.loads((root / "uv.lock").read_text(encoding="utf-8"))["package"]}
    pinned = dict(re.findall(r"^([\w.-]+)==([^\s;]+)", (root / "requirements.txt").read_text(encoding="utf-8"), re.M))
    assert wanted <= set(pinned), sorted(wanted - set(pinned))
    assert {n: v for n, v in pinned.items() if n != "torch"} == {n: locked[n] for n in pinned if n != "torch"}
