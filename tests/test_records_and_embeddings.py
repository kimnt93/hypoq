import json
import sqlite3

import numpy as np
import pytest

import hypo_harness.db as db
from hypo_harness.db import build_record, import_record, list_hypotheses, reembed_all, search_hypotheses

HYPO = dict(title="Record study", statement="s", null_hypothesis="n", alt_hypothesis="a", domain="d", dataset_dependencies=["data/x.parquet"],
            methodology="m", metric_name="t", metric_value=1.5, p_value=0.02, confidence_level=0.95, status="ACCEPTED", summary_findings="found",
            report_dir="researches/res_x", pdf_path="researches/res_x/main.pdf", agent_name="hypoq-pipeline", session_id="sess_test")


def _ones32(monkeypatch):
    vec = lambda text: np.ones(32, dtype="float32") / np.sqrt(32)  # noqa: E731
    monkeypatch.setattr(db, "get_embedding", vec)
    monkeypatch.setattr(db, "get_query_embedding", vec)


def _record(**over):
    return build_record({**HYPO, **over}, {"decision": "ACCEPTED", "x": 1.0}, "researches/res_x/code/run_pipeline.py")


def _model_ids(path):
    return {r[0]: r[1] for r in sqlite3.connect(path).execute("SELECT model_name, COUNT(*) FROM hypothesis_embeddings GROUP BY 1")}


def test_record_has_no_vectors_ids_or_timestamps():
    rec = _record()
    text = json.dumps(rec)
    assert rec["schema"] == "hypoq.record/1" and "vector" not in text and "created_at" not in text and "embedding" not in text


def test_import_is_idempotent_and_creates_embedding(db_path):
    a = import_record(_record(), db_path)
    b = import_record(_record(), db_path)
    rows = list_hypotheses(db_path=db_path)
    assert a == b and len(rows) == 1 and rows[0]["status"] == "ACCEPTED"
    assert _model_ids(db_path) == {"test:fake-16": 1}
    assert sqlite3.connect(db_path).execute("SELECT COUNT(*) FROM experiments").fetchone()[0] == 1


def test_import_updates_changed_record_and_refreshes_vector(db_path):
    import_record(_record(), db_path)
    before = sqlite3.connect(db_path).execute("SELECT vector FROM hypothesis_embeddings").fetchone()[0]
    import_record(_record(statement="a different statement", status="REJECTED"), db_path)
    row = list_hypotheses(db_path=db_path)[0]
    after = sqlite3.connect(db_path).execute("SELECT vector FROM hypothesis_embeddings").fetchone()[0]
    assert row["statement"] == "a different statement" and row["status"] == "REJECTED" and before != after


def test_changing_embedding_method_is_detected_and_migrated(db_path, monkeypatch):
    import_record(_record(), db_path)
    import_record(_record(title="Second study"), db_path)
    assert reembed_all(db_path)["re_embedded"] == 0                      # nothing stale yet
    monkeypatch.setattr(db, "get_model_id", lambda: "test:other-32")
    _ones32(monkeypatch)
    stats = reembed_all(db_path)
    assert stats["re_embedded"] == 2 and stats["previous_models"] == {"test:fake-16": 2}
    assert _model_ids(db_path) == {"test:other-32": 2}
    assert reembed_all(db_path)["re_embedded"] == 0                      # idempotent
    assert reembed_all(db_path, force=True)["re_embedded"] == 2


def test_search_migrates_on_demand_instead_of_recursing(db_path, monkeypatch):
    import_record(_record(), db_path)
    monkeypatch.setattr(db, "get_model_id", lambda: "test:other-32")
    _ones32(monkeypatch)
    hits = search_hypotheses("anything", db_path=db_path)
    assert len(hits) == 1 and _model_ids(db_path) == {"test:other-32": 1}


def test_search_returns_empty_when_embedding_method_is_unavailable(db_path, monkeypatch):
    import_record(_record(), db_path)
    monkeypatch.setattr(db, "get_model_id", lambda: "test:broken")

    def broken(text):
        raise RuntimeError("model not available")

    monkeypatch.setattr(db, "get_embedding", broken)
    assert search_hypotheses("anything", db_path=db_path) == []


def test_embedding_failure_never_fabricates_a_vector(monkeypatch):
    import fastembed

    import hypo_harness.embeddings as emb

    def broken(*args, **kwargs):
        raise OSError("no network")

    monkeypatch.setattr(emb, "_MODELS", {})
    monkeypatch.setattr(fastembed, "TextEmbedding", broken)
    with pytest.raises(RuntimeError, match="could not be loaded"):
        emb.get_embedding("text")


def test_sqlite_vec_dimension_change_rebuilds_the_vector_table(db_path, monkeypatch):
    import_record(_record(), db_path)
    assert db.vector_engine(db_path)["engine"] == "sqlite-vec"
    monkeypatch.setattr(db, "get_model_id", lambda: "test:other-32")
    _ones32(monkeypatch)
    reembed_all(db_path)
    conn = sqlite3.connect(db_path)
    assert "float[32]" in conn.execute("SELECT sql FROM sqlite_master WHERE name = 'hypothesis_vec'").fetchone()[0]


def test_search_falls_back_to_exact_numpy_without_sqlite_vec(db_path, monkeypatch):
    monkeypatch.setattr(db, "_load_vec", lambda raw: False)
    db.close_pool()
    import_record(_record(), db_path)
    import_record(_record(title="Other study", statement="credit spreads"), db_path)
    assert db.vector_engine(db_path)["engine"] == "numpy"
    hits = search_hypotheses("Record study", top_k=2, min_score=-1.0, db_path=db_path)
    assert {h["title"] for h in hits} == {"Record study", "Other study"} and all("similarity_score" in h for h in hits)


def test_hybrid_search_marks_keyword_matches_and_filters(db_path):
    import_record(_record(), db_path)
    import_record(_record(title="Gold hedge study", status="REJECTED", domain="macro", statement="gold hedges equity crashes"), db_path)
    hits = search_hypotheses("gold hedges", top_k=5, min_score=-1.0, db_path=db_path)
    assert hits[0]["title"] == "Gold hedge study" and hits[0]["match"] in ("hybrid", "keyword")
    assert [h["title"] for h in search_hypotheses("gold hedges", top_k=5, status="ACCEPTED", min_score=-1.0, db_path=db_path)] == ["Record study"]
    assert [h["title"] for h in search_hypotheses("gold hedges", top_k=5, domain="macro", min_score=-1.0, db_path=db_path)] == ["Gold hedge study"]
