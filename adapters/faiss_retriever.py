"""Hybrid BM25 + dense FAISS retrieval with RRF and cross-encoder reranking."""

import hashlib
import math
from pathlib import Path
import re
from typing import Sequence


TOKEN = re.compile(r"\b\w+\b")


class RetrievalError(RuntimeError):
    """Raised when embeddings or reranker scores are invalid (NaN/Inf).

    This is typically caused by a checkpoint that failed to load correctly for
    the configured embedding/reranker model (e.g. missing/unexpected weight
    keys). Retrieval must never silently hand a non-finite score to callers.
    """


class FaissRetriever:
    RRF_K = 60
    # sentence-transformers/all-MiniLM-L6-v2: a small, widely-used, reliably
    # loadable SentenceTransformer checkpoint. The previously configured
    # jinaai/jina-embeddings-v2-base-en reported many MISSING/UNEXPECTED
    # parameters when loading in this environment, silently producing
    # non-finite (NaN) embeddings and therefore NaN retrieval scores.
    EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
    RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    def __init__(self, cache_dir: str = ".cache/embeddings"):
        self._cache_dir = Path(cache_dir)
        self._signature: str | None = None
        self._documents: list[str] = []
        self._tokens: list[list[str]] = []
        self._document_frequency: dict[str, int] = {}
        self._embeddings = None
        self._index = None
        self._encoder = None
        self._reranker = None

    def build(self, documents: Sequence[str]) -> None:
        values = list(documents)
        signature = hashlib.sha256("\0".join(values).encode("utf-8")).hexdigest()
        if signature == self._signature:
            return
        self._documents = values
        self._signature = signature
        self._tokens = [self._tokenize(document) for document in values]
        self._document_frequency = self._build_document_frequency(self._tokens)
        self._embeddings = self._load_or_encode(values, signature)
        import faiss

        self._index = faiss.IndexFlatIP(self._embeddings.shape[1])
        self._index.add(self._embeddings)

    def search(self, query: str, top_k: int = 1) -> list[dict]:
        if self._index is None:
            raise RuntimeError("Retriever index has not been built")
        lexical = self._bm25_ranking(query)
        dense = self._dense_ranking(query)
        fused = self._rrf(lexical, dense)
        candidates = sorted(fused, key=fused.get, reverse=True)[:min(10, len(self._documents))]
        ranked = self._rerank(query, candidates, fused)
        # Scale-free "clear winner" signal, independent of whatever units the
        # returned score below happens to be in (an RRF fusion value, or a
        # cross-encoder relevance logit -- neither is a calibrated confidence,
        # so neither should be judged by an absolute or even relative magnitude
        # threshold on its own; see EvaluationService._accept_retrieval_match).
        # This instead asks a rank/order question that needs no calibration at
        # all: did BM25 (lexical) and the dense embedding search -- two
        # independent retrieval signals already computed above -- *unanimously*
        # rank the same document #1, and did the cross-encoder reranker leave
        # that consensus winner on top rather than overriding it?
        unanimous_index = lexical[0] if lexical and dense and lexical[0] == dense[0] else None
        results = []
        for index, score in ranked[:top_k]:
            # Defense in depth: every score reaching this point has already
            # been validated upstream (embeddings and reranker output), but we
            # never hand a non-finite score to EvaluationService regardless.
            if not math.isfinite(score):
                raise RetrievalError(
                    f"Retrieval produced a non-finite score for document index {index}; refusing to return it."
                )
            results.append({
                "index": index, "chunk": self._documents[index], "score": float(score),
                "signals_agree": unanimous_index is not None and index == unanimous_index,
            })
        return results

    def _load_or_encode(self, documents: list[str], signature: str):
        import numpy as np

        # The embedding model identity is baked into the cache filename via
        # _model_cache_key(), so switching EMBEDDING_MODEL automatically
        # invalidates (never reuses) any cache file written by a previous
        # model, including stale jinaai/jina-embeddings-v2-base-en entries.
        cache_path = self._cache_dir / f"{signature}_{self._model_cache_key()}.npy"
        if cache_path.exists():
            cached = np.load(cache_path).astype("float32")
            if self._is_finite(cached):
                return cached
            # A cached embedding file is non-finite (e.g. left over from a
            # broken checkpoint that slipped past validation previously, or
            # corrupted on disk). Do not reuse it silently -- discard and
            # recompute from the currently configured model instead.
            cache_path.unlink(missing_ok=True)

        encoder = self._get_encoder()
        embeddings = encoder.encode(documents, batch_size=32, convert_to_numpy=True, show_progress_bar=False).astype("float32")
        if not self._is_finite(embeddings):
            raise RetrievalError(
                f"Embedding model '{self.EMBEDDING_MODEL}' produced non-finite (NaN/Inf) "
                "values for one or more documents. This usually means the checkpoint "
                "failed to load correctly in this environment. Refusing to build a "
                "retrieval index from invalid embeddings."
            )
        import faiss

        faiss.normalize_L2(embeddings)  # inner product is now cosine similarity
        if not self._is_finite(embeddings):
            raise RetrievalError(
                f"Embedding model '{self.EMBEDDING_MODEL}' produced a non-finite "
                "vector after normalization (likely a zero-norm embedding). "
                "Refusing to build a retrieval index from invalid embeddings."
            )
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        np.save(cache_path, embeddings)
        return embeddings

    def _dense_ranking(self, query: str) -> list[int]:
        import faiss

        vector = self._get_encoder().encode([query], convert_to_numpy=True).astype("float32")
        if not self._is_finite(vector):
            raise RetrievalError(
                f"Embedding model '{self.EMBEDDING_MODEL}' produced a non-finite query "
                "embedding. Refusing to perform dense retrieval with it."
            )
        faiss.normalize_L2(vector)
        if not self._is_finite(vector):
            raise RetrievalError(
                f"Embedding model '{self.EMBEDDING_MODEL}' produced a non-finite query "
                "embedding after normalization (likely a zero-norm embedding)."
            )
        _, indexes = self._index.search(vector, len(self._documents))
        return [int(index) for index in indexes[0] if index >= 0]

    def _bm25_ranking(self, query: str) -> list[int]:
        query_tokens = self._tokenize(query)
        total_documents = len(self._tokens)
        average_length = sum(len(tokens) for tokens in self._tokens) / max(total_documents, 1)
        scores = []
        for index, tokens in enumerate(self._tokens):
            score = 0.0
            for term in query_tokens:
                frequency = tokens.count(term)
                if not frequency:
                    continue
                inverse_frequency = math.log(1 + (total_documents - self._document_frequency.get(term, 0) + 0.5) /
                                             (self._document_frequency.get(term, 0) + 0.5))
                score += inverse_frequency * frequency * 2.5 / (frequency + 1.5 * (1 - 0.75 + 0.75 * len(tokens) / max(average_length, 1)))
            scores.append((index, score))
        return [index for index, _ in sorted(scores, key=lambda item: item[1], reverse=True)]

    def _rrf(self, *rankings: list[int]) -> dict[int, float]:
        scores: dict[int, float] = {}
        for ranking in rankings:
            for rank, index in enumerate(ranking, start=1):
                scores[index] = scores.get(index, 0.0) + 1.0 / (self.RRF_K + rank)
        return scores

    def _rerank(self, query: str, candidates: list[int], fallback: dict[int, float]) -> list[tuple[int, float]]:
        if len(candidates) < 2:
            return [(index, fallback[index]) for index in candidates]
        try:
            reranker = self._get_reranker()
            scores = [float(score) for score in reranker.predict([(query, self._documents[index]) for index in candidates])]
            if not all(math.isfinite(score) for score in scores):
                raise RetrievalError(
                    f"Cross-encoder reranker '{self.RERANK_MODEL}' returned non-finite score(s); "
                    "falling back to the fused BM25+dense ranking for this query."
                )
            return sorted(zip(candidates, scores), key=lambda item: item[1], reverse=True)
        except (OSError, RuntimeError, ValueError):
            # Retrieval remains functional if the optional reranker model is
            # unavailable or misbehaves (including RetrievalError above, a
            # RuntimeError subclass): fall back to the fused RRF score, which
            # is already validated to be finite.
            return sorted(((index, fallback[index]) for index in candidates), key=lambda item: item[1], reverse=True)

    def _get_encoder(self):
        if self._encoder is None:
            from sentence_transformers import SentenceTransformer

            self._encoder = SentenceTransformer(self.EMBEDDING_MODEL, device="cpu")
        return self._encoder

    def _get_reranker(self):
        if self._reranker is None:
            from sentence_transformers import CrossEncoder

            self._reranker = CrossEncoder(self.RERANK_MODEL, device="cpu")
        return self._reranker

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        return TOKEN.findall(text.lower())

    @staticmethod
    def _build_document_frequency(documents: list[list[str]]) -> dict[str, int]:
        frequency: dict[str, int] = {}
        for document in documents:
            for term in set(document):
                frequency[term] = frequency.get(term, 0) + 1
        return frequency

    @staticmethod
    def _is_finite(array) -> bool:
        import numpy as np

        return bool(np.isfinite(array).all())

    def _model_cache_key(self) -> str:
        return hashlib.sha256(self.EMBEDDING_MODEL.encode("utf-8")).hexdigest()[:12]
