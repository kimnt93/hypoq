import numpy as np
import pytest

from hypo_harness import config, embeddings


def test_default_model_and_ids():
    assert embeddings.get_model_name() == "BAAI/bge-small-en-v1.5"
    assert embeddings.get_model_id() == "fastembed:BAAI/bge-small-en-v1.5"


def test_model_is_configurable(monkeypatch):
    monkeypatch.setenv("HPH_EMBEDDING_MODEL", "BAAI/bge-base-en-v1.5")
    assert embeddings.get_model_id() == "fastembed:BAAI/bge-base-en-v1.5"


def test_query_instruction_is_the_bge_retrieval_prefix(monkeypatch):
    seen = []
    monkeypatch.setattr(embeddings, "get_embedding", lambda text: seen.append(text) or np.zeros(2))
    embeddings.get_query_embedding("  gold hedge  ")
    assert seen == ["Represent this sentence for searching relevant passages: gold hedge"]


def test_helpers_roundtrip():
    v = np.array([0.1, -0.25, 3.0], dtype=np.float32)
    assert np.allclose(embeddings.blob_to_vector(embeddings.vector_to_blob(v)), v)
    assert embeddings.vector_literal(v) == "[0.1,-0.25,3]"
    assert embeddings.cosine_similarity(np.array([1.0, 0.0]), np.array([[1.0, 0.0], [0.0, 1.0]])).tolist() == [1.0, 0.0]
    assert len(embeddings.cosine_similarity(np.array([1.0]), np.empty((0, 1)))) == 0


def test_model_cached_looks_only_at_the_directory(tmp_path, monkeypatch):
    monkeypatch.setenv("HPH_MODEL_CACHE", str(tmp_path / "models"))
    assert embeddings.model_cached() is False
    d = tmp_path / "models" / "models--Qdrant--bge-small-en-v1.5-onnx-Q" / "snapshots" / "x"
    d.mkdir(parents=True)
    (d / "model_optimized.onnx").write_bytes(b"x")
    assert embeddings.model_cached() is True and embeddings.model_cached("BAAI/other") is False


def test_non_english_text_is_not_translated_or_special_cased():
    """The module is English only by contract: no translation hook exists, agents translate first (skill hph-search)."""
    assert not any(hasattr(embeddings, n) for n in ("translate", "detect_language"))


@pytest.mark.real_model
def test_real_bge_small_vectors_are_384_dim_unit_norm_float32():
    vec = embeddings.get_embedding("Does gold act as a safe haven during equity crashes?")
    assert vec.shape == (384,) and vec.dtype == np.float32 and abs(float(np.linalg.norm(vec)) - 1.0) < 1e-4
    batch = embeddings.get_embeddings_batch(["a", "", "gold hedge"])
    assert batch.shape == (3, 384) and np.allclose(np.linalg.norm(batch, axis=1), 1.0, atol=1e-4)


@pytest.mark.real_model
def test_real_bge_small_ranks_relevant_english_text_first():
    q = embeddings.get_query_embedding("equity crash safe haven treasuries")
    docs = embeddings.get_embeddings_batch([
        "Safe havens in equity crashes: gold, long treasuries and bitcoin on the worst days of the stock market.",
        "Day-of-week effect in cryptocurrency returns.",
        "Overnight versus intraday returns of mega-cap stocks.",
    ])
    sims = embeddings.cosine_similarity(q, docs)
    assert int(np.argmax(sims)) == 0 and sims[0] > sims[1] + 0.05


@pytest.mark.real_model
def test_real_model_is_cached_in_the_configured_directory():
    embeddings.warm()
    assert embeddings.model_cached()
    assert str(config.model_cache_dir()).endswith("hph-models")
