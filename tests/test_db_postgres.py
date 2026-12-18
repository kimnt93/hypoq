"""PostgreSQL + pgvector adapter, driven through a recording fake of psycopg (no server needed). The SQL is what a real pgvector server would receive."""
import numpy as np
import pytest

from hypo_harness import config, db


class FakeCursor:
    def __init__(self, conn):
        self.conn, self.rowcount, self._rows = conn, 1, []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, sql, params=None):
        self.conn.log.append((" ".join(sql.split()), list(params) if params else None))
        self._rows = self.conn.respond(" ".join(sql.split()), params)

    def fetchall(self):
        return list(self._rows)

    def fetchone(self):
        return self._rows[0] if self._rows else None


class FakeConn:
    def __init__(self, dsn, responder):
        self.dsn, self.log, self.responder, self.commits, self.closed = dsn, [], responder, 0, False

    def cursor(self):
        return FakeCursor(self)

    def respond(self, sql, params):
        return self.responder(sql, params)

    def commit(self):
        self.commits += 1

    def rollback(self):
        pass

    def close(self):
        self.closed = True

    def execute(self, sql):
        self.log.append((sql, None))


HYPO_ROW = {"id": 1, "title": "Safe Havens in Equity Crashes", "statement": "s", "null_hypothesis": "n", "alt_hypothesis": "a", "domain": "macro", "status": "ACCEPTED"}
OTHER_ROW = {**HYPO_ROW, "id": 2, "title": "Other"}


def responder(sql, params):
    if "COUNT(*) AS n FROM hypotheses h LEFT JOIN" in sql:
        return [{"n": 0}]
    if "ORDER BY e.embedding <=>" in sql:
        return [{"id": 1, "cos": 0.91}]
    if "websearch_to_tsquery" in sql:
        return [{"id": 2}]
    if "SELECT hypothesis_id AS id, 1 - (embedding <=>" in sql:
        return [{"id": 2, "cos": 0.42}]
    if "SELECT * FROM hypotheses WHERE id IN" in sql:
        return [HYPO_ROW, OTHER_ROW]
    if "atttypmod" in sql:
        return [{"dim": 384}]
    if "SELECT extversion" in sql:
        return [{"extversion": "0.8.0"}]
    if sql.startswith("INSERT INTO hypotheses ("):
        return [{"id": 7}]
    return []


@pytest.fixture
def pg(monkeypatch):
    import psycopg

    monkeypatch.setenv("DATABASE_BACKEND", "postgres")
    monkeypatch.setenv("POSTGRES_HOST", "pg.test")
    monkeypatch.setenv("POSTGRES_USER", "quant")
    monkeypatch.setenv("POSTGRES_PASSWORD", "s3:cr/t")
    monkeypatch.setenv("POSTGRES_DB", "research")
    conns = []

    def connect(dsn, **kw):
        c = FakeConn(dsn, responder)
        conns.append(c)
        return c

    monkeypatch.setattr(psycopg, "connect", connect)
    return conns


def test_connects_with_the_dsn_built_from_the_environment(pg):
    db.init_db()
    assert pg[0].dsn == "postgresql://quant:s3%3Acr%2Ft@pg.test:5432/research"
    assert config.backend() == "postgres"


def test_schema_uses_pgvector_vector_384_column_and_cosine_hnsw_index(pg):
    db.init_db()
    sql = pg[0].log[0][0]
    assert "CREATE EXTENSION IF NOT EXISTS vector" in sql and "embedding vector(384) NOT NULL" in sql
    assert "USING hnsw (embedding vector_cosine_ops)" in sql and "SERIAL PRIMARY KEY" in sql and "TIMESTAMPTZ" in sql
    assert "fts5" not in sql and "AUTOINCREMENT" not in sql


def test_schema_is_created_once_per_process(pg):
    db.init_db()
    db.init_db()
    assert sum(1 for c in pg for s, _ in c.log if "CREATE EXTENSION" in s) == 1


def test_embedding_is_stored_as_a_vector_literal(pg):
    db._store_embedding(5, "text", None)
    sql, params = [e for c in pg for e in c.log if e[0].startswith("INSERT INTO hypothesis_embeddings")][0]
    assert "%s::vector" in sql and "ON CONFLICT (hypothesis_id) DO UPDATE" in sql and "?" not in sql
    assert params[0] == 5 and params[1] == "test:fake-16" and params[2].startswith("[") and params[2].endswith("]") and params[3] == 16


def test_a_new_embedding_dimension_alters_the_vector_column(pg):
    db._store_embedding(5, "text", None)                     # the fake embeds 16 dimensions, the column is vector(384)
    statements = [s for c in pg for s, _ in c.log]
    assert any("ALTER TABLE hypothesis_embeddings ALTER COLUMN embedding TYPE vector(16)" in s for s in statements)
    assert any("DELETE FROM hypothesis_embeddings" in s for s in statements)


def test_search_orders_by_cosine_distance_and_fuses_keyword_hits(pg):
    hits = db.search_hypotheses("safe haven treasuries", top_k=2, db_path=None)
    sqls = [e for c in pg for e in c.log]
    knn = [e for e in sqls if "ORDER BY e.embedding <=>" in e[0]][0]
    assert "1 - (e.embedding <=> %s::vector) AS cos" in knn[0] and "e.model_name = %s" in knn[0] and knn[1][0].startswith("[")
    assert any("websearch_to_tsquery('english', %s)" in s and "to_tsvector('english'" in s for s, _ in sqls)
    assert [h["id"] for h in hits] == [1, 2]
    assert hits[0]["similarity_score"] == 0.91 and hits[0]["match"] == "vector" and hits[1]["match"] == "keyword" and hits[1]["similarity_score"] == 0.42


def test_search_filters_are_pushed_into_sql(pg):
    db.search_hypotheses("x y z", top_k=2, domain="macro", status="accepted")
    knn = [e for c in pg for e in c.log if "ORDER BY e.embedding <=>" in e[0]][0]
    assert "UPPER(h.domain) = %s" in knn[0] and "UPPER(h.status) = %s" in knn[0] and "MACRO" in knn[1] and "ACCEPTED" in knn[1]


def test_min_score_filters_on_cosine(pg):
    hits = db.search_hypotheses("safe haven", top_k=5, min_score=0.5)
    assert [h["id"] for h in hits] == [1]


def test_insert_uses_returning_id_and_commits(pg):
    hid = db.record_hypothesis("t", "s", "n", "a", "d")
    assert hid == 7
    insert = [e for c in pg for e in c.log if e[0].startswith("INSERT INTO hypotheses (")][0]
    assert insert[0].endswith("RETURNING id") and insert[0].count("%s") == 19 and "?" not in insert[0]
    assert all(c.commits >= 1 for c in pg[:1])


def test_vector_engine_reports_the_pgvector_version(pg):
    assert db.vector_engine() == {"engine": "pgvector", "version": "0.8.0", "available": True}


def test_missing_pgvector_extension_has_a_clear_error(monkeypatch):
    import psycopg

    def failing(sql, params):
        if "CREATE EXTENSION" in sql:
            raise RuntimeError('extension "vector" is not available')
        return []

    monkeypatch.setenv("DATABASE_BACKEND", "postgres")
    monkeypatch.setattr(psycopg, "connect", lambda dsn, **kw: FakeConn(dsn, failing))
    with pytest.raises(RuntimeError, match="pgvector"):
        db.init_db()


def test_compose_ships_the_pgvector_image():
    import os

    text = open(os.path.join(os.path.dirname(__file__), "..", "docker-compose.yml"), encoding="utf-8").read()
    assert "pgvector/pgvector:pg16" in text and "profiles:" in text
