import zlib
import os
import sys

import numpy as np
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, ROOT)

CONFIG_ENV = ("DATABASE_BACKEND", "DATABASE_DSN", "DATABASE_URL", "SQLITE_PATH", "HYPOQ_DB", "POSTGRES_HOST", "POSTGRES_PORT", "POSTGRES_USER",
              "POSTGRES_PASSWORD", "POSTGRES_DB", "POSTGRES_SSLMODE", "HPH_EMBEDDING_MODEL", "HPH_ROOT", "HPH_RUN_DIR", "HPH_DAEMON_IDLE_SECS", "DH_BIN",
              "DH_HOME", "NEXT_PUBLIC_DH_URL", "HPH_HOST", "HPH_PORT")


def pytest_configure(config):
    config.addinivalue_line("markers", "real_model: uses the real BAAI/bge-small-en-v1.5 model (downloaded once into the tmp model cache or HPH_TEST_MODEL_CACHE)")


@pytest.fixture(autouse=True)
def hph_env(tmp_path, monkeypatch):
    """Every test gets its own state directory, no daemon, and no configuration leaking in from the developer's shell."""
    for name in CONFIG_ENV:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HPH_HOME", str(tmp_path / "hph-home"))
    monkeypatch.setenv("HPH_NO_DAEMON", "1")
    monkeypatch.setenv("DH_BIN", str(tmp_path / "no-such-dh"))      # data-harness is absent unless a test installs a stand-in
    import hypo_harness.db as db

    db.close_pool()
    db._READY.clear()
    yield
    db.reuse_connections(False)


@pytest.fixture(autouse=True)
def fake_embeddings(request, monkeypatch):
    """Deterministic embeddings so tests never load a neural model (tests marked real_model use the real one)."""
    if request.node.get_closest_marker("real_model"):
        monkeypatch.setenv("HPH_MODEL_CACHE", os.environ.get("HPH_TEST_MODEL_CACHE") or os.path.join(ROOT, ".pytest_cache", "hph-models"))
        import hypo_harness.embeddings as emb

        try:
            emb.warm()
        except RuntimeError as exc:             # offline machine: the model is the one thing that needs the network
            if os.environ.get("HPH_REQUIRE_MODEL"):
                raise
            pytest.skip(f"embedding model not available: {exc}")
        return
    import hypo_harness.db as db

    def fake(text):
        rng = np.random.default_rng(zlib.crc32(text.encode("utf-8")))
        v = rng.normal(size=16).astype("float32")
        return v / np.linalg.norm(v)

    monkeypatch.setattr(db, "get_embedding", fake)
    monkeypatch.setattr(db, "get_query_embedding", fake)
    monkeypatch.setattr(db, "get_model_id", lambda: "test:fake-16")


@pytest.fixture
def db_path(tmp_path):
    from hypo_harness.db import init_db

    path = str(tmp_path / "test.db")
    init_db(path)
    return path
