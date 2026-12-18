"""Database and semantic search for hypo-harness.

Two backends chosen by DATABASE_BACKEND / DATABASE_DSN (see `hypo_harness.config`):
  sqlite    SQLite + `sqlite-vec` (`vec0` virtual table, native KNN with cosine distance). If the extension cannot be loaded the search falls back to an
            exact NumPy cosine over the stored vectors. An FTS5 index adds keyword hits.
  postgres  PostgreSQL + `pgvector` (`vector(384)` column, cosine `<=>`, HNSW index) and a full-text index for keyword hits.

`search_hypotheses` is hybrid: the vector neighbours and the keyword matches are fused by reciprocal rank (vectors weigh more); the reported
`similarity_score` is always the cosine of the query to the hypothesis. Every function takes an optional DSN (`db_path`) that overrides the environment.
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from . import config
from .embeddings import (  # noqa: F401  (monkeypatched by tests, re-exported for the compatibility shim)
    blob_to_vector,
    cosine_similarity,
    get_embedding,
    get_model_id,
    get_query_embedding,
    vector_literal,
    vector_to_blob,
)

DEFAULT_DIM = 384
RRF_K = 60
KEYWORD_WEIGHT = 0.3
RECORD_SCHEMA = "hypoq.record/1"          # on-disk format of researches/*/results/hypothesis_record.json (unchanged since the first studies)

def _default_dsn() -> str:
    try:
        return config.dsn()
    except config.ConfigError:
        return ""


DEFAULT_DB_URI = DEFAULT_DB_PATH = _default_dsn()     # read by two historical pipelines through the `hypoq.db` alias; new code passes nothing and lets the environment decide

# ------------------------------------------------------------------------------------------------ schema
_TABLES = """
CREATE TABLE IF NOT EXISTS sessions (
    session_id TEXT PRIMARY KEY,
    created_at {ts} NOT NULL,
    agents TEXT NOT NULL,
    topic TEXT,
    status TEXT DEFAULT 'ACTIVE',
    notes TEXT
);
CREATE TABLE IF NOT EXISTS hypotheses (
    id {pk},
    session_id TEXT REFERENCES sessions(session_id),
    agent_name TEXT,
    title TEXT NOT NULL,
    statement TEXT NOT NULL,
    null_hypothesis TEXT NOT NULL,
    alt_hypothesis TEXT NOT NULL,
    domain TEXT NOT NULL,
    dataset_dependencies TEXT,
    methodology TEXT,
    metric_name TEXT,
    metric_value {real},
    p_value {real},
    confidence_level {real} DEFAULT 0.95,
    status TEXT NOT NULL DEFAULT 'PENDING',
    summary_findings TEXT,
    report_dir TEXT,
    pdf_path TEXT,
    created_at {ts} NOT NULL,
    updated_at {ts} NOT NULL
);
CREATE TABLE IF NOT EXISTS experiments (
    id {pk},
    hypothesis_id INTEGER REFERENCES hypotheses(id) ON DELETE CASCADE,
    session_id TEXT REFERENCES sessions(session_id),
    agent_name TEXT,
    code_path TEXT,
    start_time {ts},
    end_time {ts},
    duration_seconds {real},
    metrics_json TEXT,
    status TEXT DEFAULT 'SUCCESS',
    log_output TEXT
);
"""

SQLITE_SCHEMA = _TABLES.format(ts="TEXT", pk="INTEGER PRIMARY KEY AUTOINCREMENT", real="REAL") + """
CREATE TABLE IF NOT EXISTS hypothesis_embeddings (
    hypothesis_id INTEGER PRIMARY KEY REFERENCES hypotheses(id) ON DELETE CASCADE,
    model_name TEXT NOT NULL,
    vector BLOB NOT NULL,
    dimensions INTEGER NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE VIRTUAL TABLE IF NOT EXISTS hypotheses_fts USING fts5(
    title, statement, null_hypothesis, alt_hypothesis, summary_findings, domain, content='hypotheses', content_rowid='id'
);
CREATE TRIGGER IF NOT EXISTS hypotheses_ai AFTER INSERT ON hypotheses BEGIN
    INSERT INTO hypotheses_fts(rowid, title, statement, null_hypothesis, alt_hypothesis, summary_findings, domain)
    VALUES (new.id, new.title, new.statement, new.null_hypothesis, new.alt_hypothesis, new.summary_findings, new.domain);
END;
CREATE TRIGGER IF NOT EXISTS hypotheses_ad AFTER DELETE ON hypotheses BEGIN
    INSERT INTO hypotheses_fts(hypotheses_fts, rowid, title, statement, null_hypothesis, alt_hypothesis, summary_findings, domain)
    VALUES ('delete', old.id, old.title, old.statement, old.null_hypothesis, old.alt_hypothesis, old.summary_findings, old.domain);
END;
CREATE TRIGGER IF NOT EXISTS hypotheses_au AFTER UPDATE ON hypotheses BEGIN
    INSERT INTO hypotheses_fts(hypotheses_fts, rowid, title, statement, null_hypothesis, alt_hypothesis, summary_findings, domain)
    VALUES ('delete', old.id, old.title, old.statement, old.null_hypothesis, old.alt_hypothesis, old.summary_findings, old.domain);
    INSERT INTO hypotheses_fts(rowid, title, statement, null_hypothesis, alt_hypothesis, summary_findings, domain)
    VALUES (new.id, new.title, new.statement, new.null_hypothesis, new.alt_hypothesis, new.summary_findings, new.domain);
END;
"""

POSTGRES_SCHEMA = "CREATE EXTENSION IF NOT EXISTS vector;\n" + _TABLES.format(
    ts="TIMESTAMPTZ", pk="SERIAL PRIMARY KEY", real="DOUBLE PRECISION") + f"""
CREATE TABLE IF NOT EXISTS hypothesis_embeddings (
    hypothesis_id INTEGER PRIMARY KEY REFERENCES hypotheses(id) ON DELETE CASCADE,
    model_name TEXT NOT NULL,
    embedding vector({DEFAULT_DIM}) NOT NULL,
    dimensions INTEGER NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS hypothesis_embeddings_hnsw ON hypothesis_embeddings USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS hypotheses_fts_idx ON hypotheses USING gin (
    to_tsvector('english', coalesce(title,'') || ' ' || coalesce(statement,'') || ' ' || coalesce(null_hypothesis,'') || ' ' ||
                coalesce(alt_hypothesis,'') || ' ' || coalesce(summary_findings,'') || ' ' || coalesce(domain,'')));
"""

_FTS_EXPR = ("to_tsvector('english', coalesce(title,'') || ' ' || coalesce(statement,'') || ' ' || coalesce(null_hypothesis,'') || ' ' || "
             "coalesce(alt_hypothesis,'') || ' ' || coalesce(summary_findings,'') || ' ' || coalesce(domain,''))")


# ------------------------------------------------------------------------------------------------ connections
def parse_db_uri(db_uri: Optional[str] = None) -> Tuple[str, str]:
    """-> (backend, target) for an explicit DSN or path, or for the environment when None."""
    return config.parse_dsn(db_uri) if db_uri else config.parse_dsn(config.dsn())


class Conn:
    """One connection with the same small interface on both backends. SQL is written with `?` placeholders."""

    def __init__(self, raw, backend: str, key: str, pooled: bool = False):
        self.raw, self.backend, self.key, self.pooled = raw, backend, key, pooled
        self.has_vec = False

    # statements -----------------------------------------------------------------------------------
    def _sql(self, sql: str) -> str:
        return sql.replace("?", "%s") if self.backend == "postgres" else sql

    def rows(self, sql: str, params=()) -> List[Dict[str, Any]]:
        if self.backend == "postgres":
            with self.raw.cursor() as cur:
                cur.execute(self._sql(sql), list(params))
                out = [_clean(dict(r)) for r in cur.fetchall()]
            self.raw.commit()          # end the read transaction: a pooled connection must not sit idle inside one
            return out
        return [dict(r) for r in self.raw.execute(sql, list(params)).fetchall()]

    def run(self, sql: str, params=()) -> int:
        """Executes and commits one write; returns the affected row count."""
        try:
            if self.backend == "postgres":
                with self.raw.cursor() as cur:
                    cur.execute(self._sql(sql), list(params))
                    n = cur.rowcount
            else:
                n = self.raw.execute(sql, list(params)).rowcount
            self.raw.commit()
            return n
        except Exception:
            self.raw.rollback()
            raise

    def insert(self, sql: str, params=()) -> int:
        """INSERT returning the new primary key."""
        try:
            if self.backend == "postgres":
                with self.raw.cursor() as cur:
                    cur.execute(self._sql(sql) + " RETURNING id", list(params))
                    new_id = cur.fetchone()["id"]
            else:
                new_id = self.raw.execute(sql, list(params)).lastrowid
            self.raw.commit()
            return new_id
        except Exception:
            self.raw.rollback()
            raise

    def script(self, sql: str) -> None:
        if self.backend == "postgres":
            with self.raw.cursor() as cur:
                cur.execute(sql)
            self.raw.commit()
        else:
            self.raw.executescript(sql)
            self.raw.commit()

    def now(self):
        stamp = datetime.now(timezone.utc)
        return stamp if self.backend == "postgres" else stamp.replace(tzinfo=None).isoformat() + "Z"

    def close(self) -> None:
        if not self.pooled:
            self.raw.close()


def _clean(row: Dict[str, Any]) -> Dict[str, Any]:
    return {k: (v.isoformat() if isinstance(v, datetime) else v) for k, v in row.items()}


_POOL: Dict[str, Conn] = {}
_REUSE = False
_READY: set = set()


def reuse_connections(on: bool = True) -> None:
    """The daemon keeps one open connection per DSN; every other process opens and closes its own."""
    global _REUSE
    _REUSE = on
    if not on:
        close_pool()


def close_pool() -> None:
    for c in list(_POOL.values()):
        try:
            c.raw.close()
        except Exception:
            pass
    _POOL.clear()
    _READY.clear()


def _load_vec(raw) -> bool:
    try:
        import sqlite_vec

        raw.enable_load_extension(True)
        try:
            sqlite_vec.load(raw)
        finally:
            raw.enable_load_extension(False)
        return True
    except Exception:
        return False


def _open(db_uri: Optional[str]) -> Conn:
    kind, target = parse_db_uri(db_uri)
    key = f"{kind}:{target}"
    if kind == "postgres":
        import psycopg
        from psycopg.rows import dict_row

        return Conn(psycopg.connect(target, row_factory=dict_row), kind, key)
    if target != ":memory:":
        os.makedirs(os.path.dirname(os.path.abspath(target)), exist_ok=True)
    raw = sqlite3.connect(target)
    raw.row_factory = sqlite3.Row
    raw.execute("PRAGMA foreign_keys = ON;")
    c = Conn(raw, kind, key)
    c.has_vec = _load_vec(raw)
    return c


def get_connection(db_uri: Optional[str] = None) -> Conn:
    """A connection (pooled in the daemon). Always `close()` it: closing a pooled connection is a no-op."""
    if not _REUSE:
        return _open(db_uri)
    kind, target = parse_db_uri(db_uri)
    key = f"{kind}:{target}"
    c = _POOL.get(key)
    if c is not None:
        try:
            if kind == "sqlite" and target != ":memory:" and not os.path.exists(target):
                raise sqlite3.OperationalError("database file removed")
            c.rows("SELECT 1 AS ok") if kind == "sqlite" else c.raw.execute("SELECT 1")
            return c
        except Exception:
            _POOL.pop(key, None)
            _READY.discard(key)
            try:
                c.raw.close()
            except Exception:
                pass
    c = _open(db_uri)
    c.pooled = True
    _POOL[key] = c
    return c


def init_db(db_uri: Optional[str] = None) -> None:
    """Creates the tables on first use (once per process and database)."""
    kind, target = parse_db_uri(db_uri)
    key = f"{kind}:{target}"
    if key in _READY and (kind == "postgres" or target == ":memory:" or os.path.exists(target)):
        return
    conn = get_connection(db_uri)
    try:
        try:
            conn.script(POSTGRES_SCHEMA if kind == "postgres" else SQLITE_SCHEMA)
        except Exception as exc:
            if kind == "postgres":
                conn.raw.rollback()
                raise RuntimeError(f"cannot create the PostgreSQL schema ({exc}); the server needs the pgvector extension "
                                   "(image pgvector/pgvector:pg16) and a role allowed to CREATE EXTENSION vector") from exc
            raise
    finally:
        conn.close()
    _READY.add(key)


def vector_engine(db_uri: Optional[str] = None) -> Dict[str, Any]:
    """Which engine answers the KNN query: `sqlite-vec` (vec0), `numpy` (exact fallback) or `pgvector`."""
    conn = get_connection(db_uri)
    try:
        if conn.backend == "postgres":
            row = conn.rows("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
            return {"engine": "pgvector", "version": row[0]["extversion"] if row else None, "available": bool(row)}
        if conn.has_vec:
            return {"engine": "sqlite-vec", "version": conn.raw.execute("select vec_version()").fetchone()[0], "available": True}
        return {"engine": "numpy", "version": None, "available": False, "note": "sqlite-vec could not be loaded: exact NumPy cosine is used"}
    finally:
        conn.close()


# ------------------------------------------------------------------------------------------------ embeddings
def build_hypothesis_text_for_embedding(hypo: Dict[str, Any]) -> str:
    """Structured English text of a hypothesis, the document that is embedded."""
    return (
        f"Domain: {hypo.get('domain', '')}. Title: {hypo.get('title', '')}. "
        f"Statement: {hypo.get('statement', '')}. "
        f"Null Hypothesis (H0): {hypo.get('null_hypothesis', '')}. "
        f"Alternative Hypothesis (H1): {hypo.get('alt_hypothesis', '')}. "
        f"Empirical Findings: {hypo.get('summary_findings') or ''}"
    ).strip()


def _vec_dim(conn: Conn) -> Optional[int]:
    row = conn.raw.execute("SELECT sql FROM sqlite_master WHERE name = 'hypothesis_vec'").fetchone()
    m = re.search(r"float\[(\d+)\]", row[0]) if row else None
    return int(m.group(1)) if m else None


def _ensure_vec_table(conn: Conn, dim: int) -> None:
    if _vec_dim(conn) == dim:
        return
    conn.raw.execute("DROP TABLE IF EXISTS hypothesis_vec")
    conn.raw.execute(f"CREATE VIRTUAL TABLE hypothesis_vec USING vec0(hypothesis_id integer primary key, embedding float[{dim}] distance_metric=cosine)")
    conn.raw.commit()


def _ensure_pg_dim(conn: Conn, dim: int) -> None:
    cur = conn.rows("SELECT atttypmod AS dim FROM pg_attribute WHERE attrelid = 'hypothesis_embeddings'::regclass AND attname = 'embedding'")
    if cur and cur[0]["dim"] != dim:      # another model with another dimension: old vectors are meaningless, `hph db-migrate` refills them
        conn.run("DROP INDEX IF EXISTS hypothesis_embeddings_hnsw")
        conn.run("DELETE FROM hypothesis_embeddings")
        conn.run(f"ALTER TABLE hypothesis_embeddings ALTER COLUMN embedding TYPE vector({int(dim)})")
        conn.run("CREATE INDEX IF NOT EXISTS hypothesis_embeddings_hnsw ON hypothesis_embeddings USING hnsw (embedding vector_cosine_ops)")


def _store_embedding(hypothesis_id: int, text: str, db_uri: Optional[str] = None) -> None:
    """Embeds `text` with the active model and upserts the vector with the id of the model that produced it."""
    vec = get_embedding(text)
    model_id, dim = get_model_id(), len(vec)
    conn = get_connection(db_uri)
    try:
        if conn.backend == "postgres":
            _ensure_pg_dim(conn, dim)
            conn.run("""INSERT INTO hypothesis_embeddings (hypothesis_id, model_name, embedding, dimensions, updated_at)
                        VALUES (?, ?, ?::vector, ?, NOW())
                        ON CONFLICT (hypothesis_id) DO UPDATE SET model_name = EXCLUDED.model_name, embedding = EXCLUDED.embedding,
                            dimensions = EXCLUDED.dimensions, updated_at = NOW()""", (hypothesis_id, model_id, vector_literal(vec), dim))
            return
        blob = vector_to_blob(vec)
        conn.run("INSERT OR REPLACE INTO hypothesis_embeddings (hypothesis_id, model_name, vector, dimensions, updated_at) VALUES (?, ?, ?, ?, ?)",
                 (hypothesis_id, model_id, blob, dim, conn.now()))
        if conn.has_vec:
            _ensure_vec_table(conn, dim)
            conn.raw.execute("DELETE FROM hypothesis_vec WHERE hypothesis_id = ?", (hypothesis_id,))
            conn.raw.execute("INSERT INTO hypothesis_vec(hypothesis_id, embedding) VALUES (?, ?)", (hypothesis_id, blob))
            conn.raw.commit()
    finally:
        conn.close()


def stale_count(db_uri: Optional[str] = None) -> int:
    """Hypotheses without a vector from the active model."""
    init_db(db_uri)
    conn = get_connection(db_uri)
    try:
        return conn.rows("SELECT COUNT(*) AS n FROM hypotheses h LEFT JOIN hypothesis_embeddings e ON h.id = e.hypothesis_id "
                         "WHERE e.model_name IS NULL OR e.model_name != ?", (get_model_id(),))[0]["n"]
    finally:
        conn.close()


def _rebuild_vec_index(db_uri: Optional[str]) -> None:
    """sqlite: make hypothesis_vec mirror hypothesis_embeddings (covers a database written while sqlite-vec was unavailable)."""
    conn = get_connection(db_uri)
    try:
        if conn.backend != "sqlite" or not conn.has_vec:
            return
        stored = conn.raw.execute("SELECT hypothesis_id, vector, dimensions FROM hypothesis_embeddings WHERE model_name = ?", (get_model_id(),)).fetchall()
        if not stored:
            return
        _ensure_vec_table(conn, stored[0]["dimensions"])
        have = {r[0] for r in conn.raw.execute("SELECT hypothesis_id FROM hypothesis_vec").fetchall()}
        for r in stored:
            if r["hypothesis_id"] not in have and r["dimensions"] == stored[0]["dimensions"]:
                conn.raw.execute("INSERT INTO hypothesis_vec(hypothesis_id, embedding) VALUES (?, ?)", (r["hypothesis_id"], r["vector"]))
        conn.raw.commit()
    finally:
        conn.close()


def reembed_all(db_uri: Optional[str] = None, force: bool = False) -> Dict[str, Any]:
    """Recomputes every vector that is missing or was made by another model (`force=True`: all of them). Raises if the model cannot run."""
    init_db(db_uri)
    model_id = get_model_id()
    conn = get_connection(db_uri)
    try:
        rows = conn.rows("SELECT h.*, e.model_name AS emb_model FROM hypotheses h LEFT JOIN hypothesis_embeddings e ON h.id = e.hypothesis_id ORDER BY h.id")
    finally:
        conn.close()
    previous: Dict[str, int] = {}
    todo = []
    for r in rows:
        previous[r["emb_model"] or "none"] = previous.get(r["emb_model"] or "none", 0) + 1
        if force or r["emb_model"] != model_id:
            todo.append(r)
    for r in todo:
        _store_embedding(r["id"], build_hypothesis_text_for_embedding(r), db_uri)
    if not todo:
        _rebuild_vec_index(db_uri)
    return {"model": model_id, "total": len(rows), "re_embedded": len(todo), "previous_models": previous}


def sync_all_embeddings(db_uri: Optional[str] = None) -> int:
    return reembed_all(db_uri)["re_embedded"]


def refresh_embedding(hypothesis_id: int, db_uri: Optional[str] = None) -> None:
    hypo = get_hypothesis(hypothesis_id, db_uri)
    if hypo:
        _store_embedding(hypothesis_id, build_hypothesis_text_for_embedding(hypo), db_uri)


# ------------------------------------------------------------------------------------------------ CRUD
def create_session(session_id: str, agents: List[str], topic: Optional[str] = None, notes: Optional[str] = None, db_path: Optional[str] = None) -> str:
    init_db(db_path)
    conn = get_connection(db_path)
    try:
        agents_str = json.dumps(agents) if isinstance(agents, list) else str(agents)
        verb = "INSERT" if conn.backend == "postgres" else "INSERT OR REPLACE"
        tail = " ON CONFLICT (session_id) DO NOTHING" if conn.backend == "postgres" else ""
        conn.run(f"{verb} INTO sessions (session_id, created_at, agents, topic, status, notes) VALUES (?, ?, ?, ?, 'ACTIVE', ?){tail}",
                 (session_id, conn.now(), agents_str, topic, notes))
    finally:
        conn.close()
    return session_id


def record_hypothesis(title: str, statement: str, null_hypothesis: str, alt_hypothesis: str, domain: str, session_id: Optional[str] = None,
                      agent_name: Optional[str] = None, dataset_dependencies: Optional[List[str]] = None, methodology: Optional[str] = None,
                      metric_name: Optional[str] = None, metric_value: Optional[float] = None, p_value: Optional[float] = None,
                      confidence_level: float = 0.95, status: str = "PENDING", summary_findings: Optional[str] = None,
                      report_dir: Optional[str] = None, pdf_path: Optional[str] = None, db_path: Optional[str] = None) -> int:
    """Inserts a hypothesis and creates its embedding."""
    init_db(db_path)
    conn = get_connection(db_path)
    try:
        now = conn.now()
        if session_id:
            verb = "INSERT" if conn.backend == "postgres" else "INSERT OR IGNORE"
            tail = " ON CONFLICT (session_id) DO NOTHING" if conn.backend == "postgres" else ""
            conn.run(f"{verb} INTO sessions (session_id, created_at, agents, topic, status) VALUES (?, ?, ?, ?, 'ACTIVE'){tail}",
                     (session_id, now, json.dumps([agent_name or "harness"]), title))
        hypo_id = conn.insert(
            """INSERT INTO hypotheses (session_id, agent_name, title, statement, null_hypothesis, alt_hypothesis, domain, dataset_dependencies,
                   methodology, metric_name, metric_value, p_value, confidence_level, status, summary_findings, report_dir, pdf_path, created_at, updated_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (session_id, agent_name, title, statement, null_hypothesis, alt_hypothesis, domain, json.dumps(dataset_dependencies or []), methodology,
             metric_name, metric_value, p_value, confidence_level, status.upper(), summary_findings, report_dir, pdf_path, now, now))
    finally:
        conn.close()
    try:
        refresh_embedding(hypo_id, db_path)
    except Exception as err:
        print(f"[Warning] Failed to generate the embedding of hypothesis {hypo_id}: {err} (run `hph db-migrate` later)")
    return hypo_id


_UPDATABLE = ("agent_name", "statement", "null_hypothesis", "alt_hypothesis", "domain", "dataset_dependencies", "methodology", "metric_name",
              "metric_value", "p_value", "confidence_level", "status", "summary_findings", "report_dir", "pdf_path")


def update_hypothesis_fields(hypothesis_id: int, db_path: Optional[str] = None, **fields: Any) -> bool:
    """Updates any of `_UPDATABLE` (None values are skipped) and refreshes the embedding."""
    cols = {k: v for k, v in fields.items() if k in _UPDATABLE and v is not None}
    if "dataset_dependencies" in cols and not isinstance(cols["dataset_dependencies"], str):
        cols["dataset_dependencies"] = json.dumps(cols["dataset_dependencies"])
    if "status" in cols:
        cols["status"] = cols["status"].upper()
    if not cols:
        return False
    init_db(db_path)
    conn = get_connection(db_path)
    try:
        sets = [f"{k} = ?" for k in cols] + ["updated_at = ?"]
        ok = conn.run(f"UPDATE hypotheses SET {', '.join(sets)} WHERE id = ?", [*cols.values(), conn.now(), hypothesis_id]) > 0
    finally:
        conn.close()
    if ok:
        try:
            refresh_embedding(hypothesis_id, db_path)
        except Exception as err:
            print(f"[Warning] Failed to refresh the embedding of hypothesis {hypothesis_id}: {err} (run `hph db-migrate` later)")
    return ok


def update_hypothesis_status(hypothesis_id: int, status: str, metric_name: Optional[str] = None, metric_value: Optional[float] = None,
                             p_value: Optional[float] = None, summary_findings: Optional[str] = None, report_dir: Optional[str] = None,
                             pdf_path: Optional[str] = None, db_path: Optional[str] = None) -> bool:
    return update_hypothesis_fields(hypothesis_id, db_path, status=status, metric_name=metric_name, metric_value=metric_value, p_value=p_value,
                                    summary_findings=summary_findings, report_dir=report_dir, pdf_path=pdf_path)


def get_hypothesis(hypothesis_id: int, db_path: Optional[str] = None) -> Optional[Dict[str, Any]]:
    init_db(db_path)
    conn = get_connection(db_path)
    try:
        rows = conn.rows("SELECT * FROM hypotheses WHERE id = ?", (hypothesis_id,))
        return rows[0] if rows else None
    finally:
        conn.close()


def list_hypotheses(status: Optional[str] = None, domain: Optional[str] = None, agent: Optional[str] = None, limit: int = 100,
                    db_path: Optional[str] = None) -> List[Dict[str, Any]]:
    init_db(db_path)
    sql, params = "SELECT * FROM hypotheses WHERE 1=1", []
    for col, val in (("status", status), ("domain", domain), ("agent_name", agent)):
        if val:
            sql += f" AND UPPER({col}) = ?"
            params.append(val.upper())
    conn = get_connection(db_path)
    try:
        return conn.rows(sql + " ORDER BY id DESC LIMIT ?", [*params, int(limit)])
    finally:
        conn.close()


def find_hypothesis_id_by_title(title: str, db_path: Optional[str] = None) -> Optional[int]:
    init_db(db_path)
    conn = get_connection(db_path)
    try:
        rows = conn.rows("SELECT id FROM hypotheses WHERE title = ? ORDER BY id DESC LIMIT 1", (title,))
        return rows[0]["id"] if rows else None
    finally:
        conn.close()


def status_by_report_dir(report_dir: str, db_path: Optional[str] = None) -> Optional[str]:
    """Status of the newest hypothesis registered for a research folder (used by the audit)."""
    init_db(db_path)
    conn = get_connection(db_path)
    try:
        rows = conn.rows("SELECT status FROM hypotheses WHERE report_dir = ? ORDER BY id DESC LIMIT 1", (report_dir,))
        return rows[0]["status"] if rows else None
    finally:
        conn.close()


def upsert_hypothesis(title: str, db_path: Optional[str] = None, **fields: Any) -> int:
    """Idempotent registration: re-running a pipeline or re-importing a record updates its row instead of duplicating it."""
    existing = find_hypothesis_id_by_title(title, db_path)
    if existing is None:
        return record_hypothesis(title=title, db_path=db_path, **fields)
    update_hypothesis_fields(existing, db_path, **fields)
    return existing


def record_experiment(hypothesis_id: int, session_id: Optional[str], agent_name: str, code_path: str, duration_seconds: float, metrics: Dict[str, Any],
                      status: str = "SUCCESS", log_output: Optional[str] = None, db_path: Optional[str] = None) -> int:
    init_db(db_path)
    conn = get_connection(db_path)
    try:
        now = conn.now()
        return conn.insert("""INSERT INTO experiments (hypothesis_id, session_id, agent_name, code_path, start_time, end_time, duration_seconds, metrics_json,
                                  status, log_output) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                           (hypothesis_id, session_id, agent_name, code_path, now, now, duration_seconds, json.dumps(metrics, default=str), status, log_output))
    finally:
        conn.close()


def replace_experiments(hypothesis_id: int, session_id: Optional[str], agent_name: str, code_path: str, metrics: Dict[str, Any], status: str = "SUCCESS",
                        duration_seconds: float = 0.0, db_path: Optional[str] = None) -> int:
    """Makes `metrics` the single experiment of a hypothesis (idempotent import; `record_experiment` appends run history instead)."""
    init_db(db_path)
    conn = get_connection(db_path)
    try:
        conn.run("DELETE FROM experiments WHERE hypothesis_id = ?", (hypothesis_id,))
    finally:
        conn.close()
    return record_experiment(hypothesis_id, session_id, agent_name, code_path, duration_seconds, metrics, status=status, db_path=db_path)


# ------------------------------------------------------------------------------------------------ semantic + keyword search
def _keyword_query(text: str) -> str:
    tokens = re.findall(r"[A-Za-z0-9]{3,}", text)
    return " OR ".join(f'"{t}"' for t in dict.fromkeys(t.lower() for t in tokens))


def _filters(domain: Optional[str], status: Optional[str], alias: str = "h") -> Tuple[str, List[Any]]:
    sql, params = "", []
    if domain:
        sql += f" AND UPPER({alias}.domain) = ?"
        params.append(domain.upper())
    if status:
        sql += f" AND UPPER({alias}.status) = ?"
        params.append(status.upper())
    return sql, params


def _vector_hits(conn: Conn, qvec, k: int, domain: Optional[str], status: Optional[str]) -> List[Tuple[int, float]]:
    """[(hypothesis_id, cosine)] best first, vectors of the active model only."""
    model_id = get_model_id()
    where, fparams = _filters(domain, status)
    if conn.backend == "postgres":
        lit = vector_literal(qvec)
        rows = conn.rows(f"""SELECT h.id AS id, 1 - (e.embedding <=> ?::vector) AS cos FROM hypotheses h JOIN hypothesis_embeddings e ON h.id = e.hypothesis_id
                             WHERE e.model_name = ? AND e.dimensions = ?{where} ORDER BY e.embedding <=> ?::vector LIMIT ?""",
                         [lit, model_id, len(qvec), *fparams, lit, k])
        return [(r["id"], float(r["cos"])) for r in rows]
    blob = vector_to_blob(qvec)
    allowed = None
    if where:
        allowed = {r["id"] for r in conn.rows(f"SELECT h.id AS id FROM hypotheses h WHERE 1=1{where}", fparams)}
    if conn.has_vec and _vec_dim(conn) == len(qvec):
        n_total = conn.raw.execute("SELECT COUNT(*) FROM hypothesis_vec").fetchone()[0]
        k_eff = max(1, min(n_total, k if allowed is None else n_total))
        found = conn.raw.execute("SELECT hypothesis_id, distance FROM hypothesis_vec WHERE embedding MATCH ? AND k = ?", (blob, k_eff)).fetchall()
        model_ok = {r["hypothesis_id"] for r in conn.raw.execute("SELECT hypothesis_id FROM hypothesis_embeddings WHERE model_name = ?", (model_id,))}
        hits = [(r[0], 1.0 - float(r[1])) for r in found if r[0] in model_ok and (allowed is None or r[0] in allowed)]
        return hits[:k]
    rows = conn.rows("SELECT hypothesis_id, vector FROM hypothesis_embeddings WHERE model_name = ? AND dimensions = ?", (model_id, len(qvec)))
    rows = [r for r in rows if allowed is None or r["hypothesis_id"] in allowed]
    if not rows:
        return []
    import numpy as np

    sims = cosine_similarity(qvec, np.vstack([blob_to_vector(r["vector"]) for r in rows]))
    order = np.argsort(-sims)[:k]
    return [(rows[i]["hypothesis_id"], float(sims[i])) for i in order]


def _keyword_hits(conn: Conn, text: str, k: int, domain: Optional[str], status: Optional[str]) -> List[int]:
    where, fparams = _filters(domain, status)
    try:
        if conn.backend == "postgres":
            rows = conn.rows(f"""SELECT h.id AS id FROM hypotheses h WHERE {_FTS_EXPR} @@ websearch_to_tsquery('english', ?){where}
                                 ORDER BY ts_rank({_FTS_EXPR}, websearch_to_tsquery('english', ?)) DESC LIMIT ?""", [text, *fparams, text, k])
            return [r["id"] for r in rows]
        match = _keyword_query(text)
        if not match:
            return []
        rows = conn.rows(f"""SELECT h.id AS id FROM hypotheses_fts JOIN hypotheses h ON h.id = hypotheses_fts.rowid
                             WHERE hypotheses_fts MATCH ?{where} ORDER BY bm25(hypotheses_fts) LIMIT ?""", [match, *fparams, k])
        return [r["id"] for r in rows]
    except Exception:
        if conn.backend == "postgres":
            conn.raw.rollback()
        return []


def _cosines(conn: Conn, ids: List[int], qvec) -> Dict[int, float]:
    if not ids:
        return {}
    model_id = get_model_id()
    marks = ",".join("?" * len(ids))
    if conn.backend == "postgres":
        rows = conn.rows(f"SELECT hypothesis_id AS id, 1 - (embedding <=> ?::vector) AS cos FROM hypothesis_embeddings WHERE model_name = ? AND dimensions = ? "
                         f"AND hypothesis_id IN ({marks})", [vector_literal(qvec), model_id, len(qvec), *ids])
        return {r["id"]: float(r["cos"]) for r in rows}
    rows = conn.rows(f"SELECT hypothesis_id, vector FROM hypothesis_embeddings WHERE model_name = ? AND dimensions = ? AND hypothesis_id IN ({marks})",
                     [model_id, len(qvec), *ids])
    return {r["hypothesis_id"]: float(cosine_similarity(qvec, blob_to_vector(r["vector"])[None, :])[0]) for r in rows}


def search_hypotheses(query: str, top_k: int = 5, min_score: float = 0.0, db_path: Optional[str] = None, domain: Optional[str] = None,
                      status: Optional[str] = None) -> List[Dict[str, Any]]:
    """Hybrid search (vector KNN + keywords), English queries. Each hit carries `similarity_score` (cosine) and `match` (hybrid | vector | keyword)."""
    clean = (query or "").strip()
    if not clean:
        return []
    init_db(db_path)
    try:
        if stale_count(db_path):
            stats = reembed_all(db_path)
            if stats["re_embedded"]:
                print(f"[hph] re-embedded {stats['re_embedded']} hypotheses with {stats['model']} (previous: {stats['previous_models']})")
        qvec = get_query_embedding(clean)
    except Exception as exc:
        print(f"[Semantic Search] Embedding model unavailable: {exc}")
        return []
    pool = max(top_k * 5, 50)
    conn = get_connection(db_path)
    try:
        vec_hits = _vector_hits(conn, qvec, pool, domain, status)
        kw_hits = _keyword_hits(conn, clean, pool, domain, status)
        cos = dict(vec_hits)
        cos.update(_cosines(conn, [i for i in kw_hits if i not in cos], qvec))
        fused: Dict[int, float] = {}
        for rank, (hid, _) in enumerate(vec_hits):
            fused[hid] = fused.get(hid, 0.0) + 1.0 / (RRF_K + rank + 1)
        for rank, hid in enumerate(kw_hits):
            if hid in cos:
                fused[hid] = fused.get(hid, 0.0) + KEYWORD_WEIGHT / (RRF_K + rank + 1)
        ranked = [hid for hid, _ in sorted(fused.items(), key=lambda kv: (-kv[1], -cos.get(kv[0], 0.0))) if cos.get(hid, -1.0) >= min_score][:top_k]
        if not ranked:
            return []
        marks = ",".join("?" * len(ranked))
        by_id = {r["id"]: r for r in conn.rows(f"SELECT * FROM hypotheses WHERE id IN ({marks})", ranked)}
    finally:
        conn.close()
    kw_set, vec_set = set(kw_hits), {h for h, _ in vec_hits}
    out = []
    for hid in ranked:
        if hid in by_id:
            item = dict(by_id[hid])
            item["similarity_score"] = round(cos[hid], 4)
            item["match"] = "hybrid" if hid in kw_set and hid in vec_set else ("keyword" if hid in kw_set else "vector")
            out.append(item)
    return out


# ------------------------------------------------------------------------------------------------ raw records
RECORD_FIELDS = ("title", "statement", "null_hypothesis", "alt_hypothesis", "domain", "dataset_dependencies", "methodology", "metric_name",
                 "metric_value", "p_value", "confidence_level", "status", "summary_findings", "report_dir", "pdf_path", "agent_name", "session_id")


def build_record(hypothesis: Dict[str, Any], results: Dict[str, Any], code_path: str) -> Dict[str, Any]:
    """Raw record of one study: hypothesis metadata and computed results, with no vectors, ids or timestamps (stable under version control)."""
    h = {k: hypothesis.get(k) for k in RECORD_FIELDS}
    if isinstance(h["dataset_dependencies"], str):
        h["dataset_dependencies"] = json.loads(h["dataset_dependencies"] or "[]")
    return {"schema": RECORD_SCHEMA, "hypothesis": h, "experiment": {"code_path": code_path, "status": "SUCCESS", "metrics": results}}


def import_record(record: Dict[str, Any], db_path: Optional[str] = None) -> int:
    """Loads one raw record (insert or update by title) and creates its embedding. Returns the hypothesis id."""
    if record.get("schema") != RECORD_SCHEMA:
        raise ValueError(f"unsupported record schema {record.get('schema')!r}; expected {RECORD_SCHEMA!r}")
    h = {k: v for k, v in record["hypothesis"].items() if k in RECORD_FIELDS}
    title = h.pop("title")
    hid = upsert_hypothesis(title, db_path=db_path, **h)
    exp = record.get("experiment")
    if exp:
        replace_experiments(hid, h.get("session_id"), h.get("agent_name") or "hypoq-pipeline", exp.get("code_path", ""), exp.get("metrics", {}),
                            status=exp.get("status", "SUCCESS"), db_path=db_path)
    return hid
