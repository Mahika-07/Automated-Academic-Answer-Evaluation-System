"""Lightweight stand-ins for faiss / sentence-transformers.

The real adapters (adapters/faiss_retriever.py, core/pdf_ocr.py,
core/grading.py) all import their heavy ML dependencies lazily, *inside*
methods rather than at module import time. That means the modules import
cleanly in any environment, and we can substitute deterministic fakes in
``sys.modules`` to exercise the full BM25 + dense + RRF + rerank pipeline in
CI/offline environments that don't have network access to download models.

These fakes implement just enough of the real APIs (normalize_L2,
IndexFlatIP.add/search, SentenceTransformer.encode, CrossEncoder.predict) to
drive the adapter's control flow and let us assert on ranking behaviour.
"""

import sys
import types
import hashlib

import numpy as np


def _deterministic_vector(text: str, dim: int = 16) -> np.ndarray:
    """Hash-based embedding: same text -> same vector, different text -> different vector."""
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    values = np.frombuffer((digest * ((dim // len(digest)) + 1))[: dim * 4], dtype=np.uint8)
    vector = values[:dim].astype("float32")
    return vector


class _FakeSentenceTransformer:
    def __init__(self, model_name, device="cpu"):
        self.model_name = model_name

    def encode(self, texts, convert_to_numpy=True, batch_size=32, show_progress_bar=False):
        return np.stack([_deterministic_vector(text) for text in texts])


class _FakeBrokenSentenceTransformer:
    """Simulates a checkpoint that failed to load correctly (as reported for
    jinaai/jina-embeddings-v2-base-en in this environment: many MISSING and
    UNEXPECTED parameters) and produces non-finite embeddings."""

    def __init__(self, model_name, device="cpu"):
        self.model_name = model_name

    def encode(self, texts, convert_to_numpy=True, batch_size=32, show_progress_bar=False):
        return np.full((len(texts), 16), np.nan, dtype="float32")


class _FakeCrossEncoder:
    def __init__(self, model_name, device="cpu"):
        self.model_name = model_name

    def predict(self, pairs):
        # Deterministic pseudo-relevance: shared-token overlap between query and doc.
        scores = []
        for query, doc in pairs:
            query_tokens = set(query.lower().split())
            doc_tokens = set(doc.lower().split())
            overlap = len(query_tokens & doc_tokens)
            scores.append(float(overlap))
        return scores


class _FakeBrokenCrossEncoder:
    """Simulates a reranker checkpoint that produces non-finite scores."""

    def __init__(self, model_name, device="cpu"):
        self.model_name = model_name

    def predict(self, pairs):
        return [float("nan") for _ in pairs]


class _FakeIndexFlatIP:
    def __init__(self, dim):
        self.dim = dim
        self._vectors = np.zeros((0, dim), dtype="float32")

    def add(self, vectors):
        self._vectors = np.concatenate([self._vectors, vectors], axis=0)

    def search(self, query, k):
        similarity = self._vectors @ query[0]
        order = np.argsort(-similarity)[:k]
        distances = similarity[order].reshape(1, -1)
        indices = order.reshape(1, -1).astype("int64")
        return distances, indices


def _fake_normalize_l2(vectors):
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    vectors /= norms


def install_fake_ml_modules(broken_embeddings: bool = False, broken_reranker: bool = False):
    """Install fake `faiss` and `sentence_transformers` modules into sys.modules.

    broken_embeddings=True swaps in a fake encoder that reproduces the reported
    bug (non-finite embeddings from a checkpoint that failed to load, e.g. the
    old jinaai/jina-embeddings-v2-base-en MISSING/UNEXPECTED parameter case).
    broken_reranker=True does the same for the cross-encoder reranker.
    """
    faiss_module = types.ModuleType("faiss")
    faiss_module.IndexFlatIP = _FakeIndexFlatIP
    faiss_module.normalize_L2 = _fake_normalize_l2
    faiss_module.write_index = lambda *a, **k: None
    faiss_module.read_index = lambda *a, **k: None
    sys.modules["faiss"] = faiss_module

    st_module = types.ModuleType("sentence_transformers")
    st_module.SentenceTransformer = _FakeBrokenSentenceTransformer if broken_embeddings else _FakeSentenceTransformer
    st_module.CrossEncoder = _FakeBrokenCrossEncoder if broken_reranker else _FakeCrossEncoder
    sys.modules["sentence_transformers"] = st_module


def uninstall_fake_ml_modules():
    sys.modules.pop("faiss", None)
    sys.modules.pop("sentence_transformers", None)
