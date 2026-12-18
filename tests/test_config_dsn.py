import pytest

from hypo_harness import config


def test_defaults_are_sqlite_in_the_state_directory(tmp_path):
    assert config.backend() == "sqlite"
    assert config.sqlite_path() == str(tmp_path / "hph-home" / "hph.db")
    assert config.dsn() == f"sqlite:///{tmp_path / 'hph-home' / 'hph.db'}"
    assert config.embedding_model() == "BAAI/bge-small-en-v1.5"


def test_default_home_is_the_equitysi_hph_cache(monkeypatch):
    monkeypatch.delenv("HPH_HOME")
    assert str(config.home()).endswith("/.cache/equitysi-hph")
    assert str(config.run_dir()).endswith("/.cache/equitysi-hph/run")


def test_sqlite_path_precedence(monkeypatch, tmp_path):
    monkeypatch.setenv("HYPOQ_DB", str(tmp_path / "legacy.db"))
    assert config.sqlite_path() == str(tmp_path / "legacy.db")          # legacy variable honoured
    monkeypatch.setenv("SQLITE_PATH", str(tmp_path / "new.db"))
    assert config.sqlite_path() == str(tmp_path / "new.db")             # the new one wins
    assert config.dsn() == f"sqlite:///{tmp_path / 'new.db'}"


def test_explicit_dsn_wins_over_everything(monkeypatch):
    monkeypatch.setenv("SQLITE_PATH", "/ignored.db")
    monkeypatch.setenv("DATABASE_DSN", "postgresql://u:p@db.example:6543/x")
    assert config.dsn() == "postgresql://u:p@db.example:6543/x"
    assert config.backend() == "postgres"                               # the scheme decides when no backend is declared


def test_legacy_database_url_is_still_read(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "postgres://u:p@h/db")
    assert config.backend() == "postgres" and config.dsn() == "postgres://u:p@h/db"


def test_postgres_dsn_defaults(monkeypatch):
    monkeypatch.setenv("DATABASE_BACKEND", "postgres")
    assert config.dsn() == "postgresql://hph@127.0.0.1:5432/hph"


def test_postgres_dsn_from_parts_quotes_special_characters(monkeypatch):
    monkeypatch.setenv("DATABASE_BACKEND", "postgres")
    monkeypatch.setenv("POSTGRES_HOST", "pg.internal")
    monkeypatch.setenv("POSTGRES_PORT", "6543")
    monkeypatch.setenv("POSTGRES_USER", "quant")
    monkeypatch.setenv("POSTGRES_PASSWORD", "p@ss/w:rd#1")
    monkeypatch.setenv("POSTGRES_DB", "research")
    monkeypatch.setenv("POSTGRES_SSLMODE", "require")
    assert config.dsn() == "postgresql://quant:p%40ss%2Fw%3Ard%231@pg.internal:6543/research?sslmode=require"
    from urllib.parse import urlsplit

    parts = urlsplit(config.dsn())
    assert parts.password == "p%40ss%2Fw%3Ard%231" and parts.hostname == "pg.internal" and parts.port == 6543


def test_backend_value_is_validated(monkeypatch):
    monkeypatch.setenv("DATABASE_BACKEND", "mysql")
    with pytest.raises(config.ConfigError, match="sqlite' or 'postgres"):
        config.backend()


def test_backend_and_dsn_must_agree(monkeypatch):
    monkeypatch.setenv("DATABASE_BACKEND", "sqlite")
    monkeypatch.setenv("DATABASE_DSN", "postgresql://u@h/db")
    with pytest.raises(config.ConfigError, match="does not match"):
        config.dsn()


def test_postgres_port_must_be_numeric(monkeypatch):
    monkeypatch.setenv("DATABASE_BACKEND", "postgres")
    monkeypatch.setenv("POSTGRES_PORT", "five")
    with pytest.raises(config.ConfigError, match="POSTGRES_PORT"):
        config.dsn()


@pytest.mark.parametrize("value,expected", [
    ("sqlite:////abs/path/x.db", ("sqlite", "/abs/path/x.db")),
    ("sqlite:///rel/x.db", ("sqlite", "rel/x.db")),
    ("sqlite://x.db", ("sqlite", "x.db")),
    ("plain.db", ("sqlite", "plain.db")),
    ("postgresql://u@h/db", ("postgres", "postgresql://u@h/db")),
    ("postgres://u@h/db", ("postgres", "postgres://u@h/db")),
])
def test_parse_dsn(value, expected):
    assert config.parse_dsn(value) == expected


def test_parse_dsn_rejects_unknown_schemes():
    with pytest.raises(config.ConfigError):
        config.parse_dsn("mysql://u:secret@h/db")


def test_redact_hides_the_password_only():
    assert config.redact("postgresql://quant:s3cret@pg:5432/db?sslmode=require") == "postgresql://quant:***@pg:5432/db?sslmode=require"
    assert config.redact("postgresql://quant@pg/db") == "postgresql://quant@pg/db"
    assert config.redact("sqlite:////x/y.db") == "sqlite:////x/y.db"
    assert "s3cret" not in config.redact("postgresql://u:s3cret@[::1]:5432/db")


def test_daemon_and_web_settings(monkeypatch):
    assert not config.daemon_disabled() is False or config.daemon_disabled()      # conftest sets HPH_NO_DAEMON=1
    monkeypatch.delenv("HPH_NO_DAEMON")
    assert config.daemon_disabled() is False and config.daemon_idle_secs() == 1800
    monkeypatch.setenv("HPH_DAEMON_IDLE_SECS", "42")
    assert config.daemon_idle_secs() == 42
    monkeypatch.setenv("HPH_DAEMON_IDLE_SECS", "nonsense")
    assert config.daemon_idle_secs() == 1800
    assert config.web_settings() == ("0.0.0.0", 9877)
    monkeypatch.setenv("HPH_PORT", "9000")
    monkeypatch.setenv("HPH_HOST", "127.0.0.1")
    assert config.web_settings() == ("127.0.0.1", 9000)
    monkeypatch.setenv("HPH_PORT", "70000")
    with pytest.raises(config.ConfigError):
        config.web_settings()


def test_dh_url_default_and_override(monkeypatch):
    assert config.dh_url() == "http://dh.equitysi.local"
    monkeypatch.setenv("NEXT_PUBLIC_DH_URL", "http://localhost:9876")
    assert config.dh_url() == "http://localhost:9876"


def test_dsn_builds_the_database_the_code_opens(monkeypatch, tmp_path):
    from hypo_harness import db

    monkeypatch.setenv("SQLITE_PATH", str(tmp_path / "sub" / "x.db"))
    db.init_db()
    assert (tmp_path / "sub" / "x.db").exists()
