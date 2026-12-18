"""English-only embeddings: fastembed (ONNX Runtime, CPU, no PyTorch) with BAAI/bge-small-en-v1.5 (384 dimensions) by default.

Vectors are float32 and L2-normalised, so the dot product is the cosine similarity. Documents are embedded as they are; queries get the BGE retrieval
instruction. The model downloads once (about 67 MB) into HPH_MODEL_CACHE and is then loaded from disk. fastembed and numpy are imported lazily.
Non-English text is not supported: agents translate a query to English before `hph search` (skill hph-search).
"""

from __future__ import annotations

import threading
from typing import List

from . import config

QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "   # BGE retrieval prefix, used for queries only
DEFAULT_MODEL = config.DEFAULT_EMBEDDING_MODEL

_MODELS: dict = {}
_LOCK = threading.Lock()


def get_model_name() -> str:
    return config.embedding_model()


def get_model_id() -> str:
    """Stored next to every vector. Vectors from another model live in another space: `hph db-migrate` recomputes rows whose id differs."""
    return f"fastembed:{get_model_name()}"


def model_cached(name: str | None = None) -> bool:
    """Is the ONNX model already on disk? Looks only at the cache directory: loads and downloads nothing."""
    name = name or get_model_name()
    cache = config.model_cache_dir()
    base = name.split("/")[-1].lower()      # fastembed fetches an ONNX build published under another owner (Qdrant/bge-small-en-v1.5-onnx-Q)
    try:
        return any(base in p.name.lower() and any(p.rglob("*.onnx")) for p in cache.iterdir() if p.name.startswith("models--"))
    except OSError:
        return False


def _load():
    name = get_model_name()
    with _LOCK:
        model = _MODELS.get(name)
        if model is None:
            try:
                from fastembed import TextEmbedding
            except ImportError as exc:
                raise RuntimeError("fastembed is not installed: run `uv sync`") from exc
            cache = config.model_cache_dir()
            cache.mkdir(parents=True, exist_ok=True)
            try:
                model = TextEmbedding(model_name=name, cache_dir=str(cache))
            except Exception as exc:
                raise RuntimeError(f"embedding model {name!r} could not be loaded ({type(exc).__name__}: {exc}); "
                                   "the first run downloads it from Hugging Face, so check the network and HPH_EMBEDDING_MODEL") from exc
            _MODELS[name] = model
    return model


def warm() -> int:
    """Load the model and run one embedding (the daemon does this once). Returns the vector dimension."""
    return len(get_embedding("warm up"))


def _normalise(arr):
    import numpy as np

    arr = np.asarray(arr, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    return arr / np.where(norms > 0, norms, 1.0)


def get_embeddings_batch(texts: List[str]):
    """(N, D) float32 matrix, unit-normalised. Empty texts become a placeholder so a vector is never missing."""
    import numpy as np

    clean = [t.strip() if t and t.strip() else "empty research hypothesis" for t in texts]
    model = _load()
    return _normalise(np.vstack([np.asarray(v, dtype=np.float32) for v in model.embed(clean)]))


def get_embedding(text: str):
    """One document vector (D,). Raises when the model cannot be loaded, never returns a vector from another model."""
    return get_embeddings_batch([text])[0]


def get_query_embedding(query: str):
    """One query vector (D,): the BGE retrieval instruction plus the query."""
    return get_embedding(QUERY_INSTRUCTION + query.strip())


def vector_to_blob(vec) -> bytes:
    import numpy as np

    return np.asarray(vec, dtype=np.float32).tobytes()


def blob_to_vector(blob: bytes):
    import numpy as np

    return np.frombuffer(blob, dtype=np.float32)


def vector_literal(vec) -> str:
    """pgvector text form: [0.1,0.2,...]."""
    return "[" + ",".join(f"{float(x):.8g}" for x in vec) + "]"


def cosine_similarity(query_vec, doc_vectors):
    """Cosine between a unit (D,) query and unit (N, D) documents."""
    import numpy as np

    if len(doc_vectors) == 0:
        return np.array([], dtype=np.float32)
    return np.clip(np.dot(doc_vectors, query_vec), -1.0, 1.0)
