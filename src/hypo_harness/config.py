"""Environment configuration. Standard library only; every value is read when asked for, never at import time.

    DATABASE_BACKEND   sqlite (default) | postgres
    DATABASE_DSN       explicit DSN (sqlite:///<path> or postgresql://...). Wins over everything below.
    SQLITE_PATH        sqlite file (default ~/.cache/equitysi-hph/hph.db; legacy HYPOQ_DB is honoured)
    POSTGRES_HOST / POSTGRES_PORT / POSTGRES_USER / POSTGRES_PASSWORD / POSTGRES_DB / POSTGRES_SSLMODE
    HPH_EMBEDDING_MODEL   fastembed model (default BAAI/bge-small-en-v1.5)
    HPH_HOME              state directory (default ~/.cache/equitysi-hph): database, model cache, daemon socket
    HPH_NO_DAEMON / HPH_DAEMON_IDLE_SECS / HPH_HOST / HPH_PORT / DH_HOME / NEXT_PUBLIC_DH_URL
"""

from __future__ import annotations

import os
from pathlib import Path
from urllib.parse import quote, urlsplit

DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_DH_URL = "http://dh.equitysi.local"
DEFAULT_HOST, DEFAULT_PORT = "0.0.0.0", 9877
SQLITE_BACKEND, POSTGRES_BACKEND = "sqlite", "postgres"


class ConfigError(ValueError):
    """An environment variable combination that cannot work (reported as one line by the CLI)."""


def _env(name: str, env=None) -> str:
    return ((os.environ if env is None else env).get(name) or "").strip()


# ------------------------------------------------------------------------------------------------ directories
def home(env=None) -> Path:
    raw = _env("HPH_HOME", env)
    return Path(raw).expanduser() if raw else Path.home() / ".cache" / "equitysi-hph"


def run_dir(env=None) -> Path:
    raw = _env("HPH_RUN_DIR", env)
    return Path(raw).expanduser() if raw else home(env) / "run"


def model_cache_dir(env=None) -> Path:
    raw = _env("HPH_MODEL_CACHE", env)
    return Path(raw).expanduser() if raw else home(env) / "models"


def repo_root(env=None) -> Path:
    """The checkout that holds researches/, templates/ and skills/: HPH_ROOT, else the source tree of this package, else the current directory or a parent."""
    raw = _env("HPH_ROOT", env)
    if raw:
        return Path(raw).expanduser().resolve()
    here = Path(__file__).resolve().parents[2]
    if (here / "researches").is_dir():
        return here
    for p in (Path.cwd(), *Path.cwd().parents):
        if (p / "researches").is_dir():
            return p
    return here


def dh_home(env=None) -> Path:
    raw = _env("DH_HOME", env)
    return Path(raw).expanduser() if raw else Path.home() / ".cache" / "equitysi-dh"


def dh_url(env=None) -> str:
    return _env("NEXT_PUBLIC_DH_URL", env) or DEFAULT_DH_URL


# ------------------------------------------------------------------------------------------------ database
def backend(env=None) -> str:
    """The configured backend. An explicit DATABASE_DSN decides by its scheme and must agree with DATABASE_BACKEND when both are set."""
    declared = _env("DATABASE_BACKEND", env).lower() or None
    if declared in ("postgresql", "pg"):
        declared = POSTGRES_BACKEND
    if declared not in (None, SQLITE_BACKEND, POSTGRES_BACKEND):
        raise ConfigError(f"DATABASE_BACKEND must be 'sqlite' or 'postgres', got {declared!r}")
    explicit = _env("DATABASE_DSN", env) or _env("DATABASE_URL", env)
    if explicit:
        found = parse_dsn(explicit)[0]
        if declared and declared != found:
            raise ConfigError(f"DATABASE_BACKEND={declared} does not match the scheme of DATABASE_DSN ({found})")
        return found
    return declared or SQLITE_BACKEND


def sqlite_path(env=None) -> str:
    raw = _env("SQLITE_PATH", env) or _env("HYPOQ_DB", env)
    return str(Path(raw).expanduser()) if raw else str(home(env) / "hph.db")


def postgres_dsn(env=None) -> str:
    host = _env("POSTGRES_HOST", env) or "127.0.0.1"
    port = _env("POSTGRES_PORT", env) or "5432"
    user = _env("POSTGRES_USER", env) or "hph"
    password = _env("POSTGRES_PASSWORD", env)
    name = _env("POSTGRES_DB", env) or "hph"
    sslmode = _env("POSTGRES_SSLMODE", env)
    if not port.isdigit():
        raise ConfigError(f"POSTGRES_PORT must be a number, got {port!r}")
    auth = quote(user, safe="") + (":" + quote(password, safe="") if password else "")
    dsn = f"postgresql://{auth}@{host}:{port}/{quote(name, safe='')}"
    return dsn + (f"?sslmode={quote(sslmode, safe='')}" if sslmode else "")


def dsn(env=None) -> str:
    """DATABASE_DSN when set, otherwise built from SQLITE_PATH or the POSTGRES_* variables."""
    explicit = _env("DATABASE_DSN", env) or _env("DATABASE_URL", env)
    kind = backend(env)
    if explicit:
        return explicit
    return f"sqlite:///{sqlite_path(env)}" if kind == SQLITE_BACKEND else postgres_dsn(env)


def parse_dsn(value: str) -> tuple[str, str]:
    """-> (backend, target). The target is a file path for sqlite and the full URL for postgres. A bare path is a sqlite file."""
    raw = value.strip()
    if raw.startswith(("postgresql://", "postgres://")):
        return POSTGRES_BACKEND, raw
    if raw.startswith("sqlite:///"):
        return SQLITE_BACKEND, raw[len("sqlite:///"):]      # sqlite:////abs/path -> /abs/path, sqlite:///rel.db -> rel.db
    if raw.startswith("sqlite://"):
        return SQLITE_BACKEND, raw[len("sqlite://"):]
    if "://" in raw:
        raise ConfigError(f"unsupported database scheme in {redact(raw)!r}")
    return SQLITE_BACKEND, raw


def redact(value: str) -> str:
    """The DSN without its password, for logs, `hph status` and API answers."""
    if "://" not in value:
        return value
    parts = urlsplit(value)
    if parts.password is None:
        return value
    host = parts.hostname or ""
    if ":" in host:
        host = f"[{host}]"
    netloc = f"{parts.username or ''}:***@{host}" + (f":{parts.port}" if parts.port else "")
    return parts._replace(netloc=netloc).geturl()


# ------------------------------------------------------------------------------------------------ embeddings, daemon, web
def embedding_model(env=None) -> str:
    return _env("HPH_EMBEDDING_MODEL", env) or DEFAULT_EMBEDDING_MODEL


def _flag(name: str, env=None) -> bool:
    return _env(name, env).lower() not in ("", "0", "false", "no", "off")


def daemon_disabled(env=None) -> bool:
    return _flag("HPH_NO_DAEMON", env)


def daemon_idle_secs(env=None) -> int:
    try:
        n = int(_env("HPH_DAEMON_IDLE_SECS", env))
    except ValueError:
        return 1800
    return n if n > 0 else 1800


def web_settings(host: str | None = None, port: int | None = None, env=None) -> tuple[str, int]:
    host = host or _env("HPH_HOST", env) or DEFAULT_HOST
    raw = port if port is not None else _env("HPH_PORT", env)
    try:
        number = int(raw) if raw not in (None, "") else DEFAULT_PORT
    except ValueError:
        raise ConfigError(f"HPH_PORT must be a number, got {raw!r}") from None
    if not 0 < number < 65536:
        raise ConfigError(f"port {number} is out of range")
    return host, number
