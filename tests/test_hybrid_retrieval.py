import math
import shutil
import tempfile
import unittest
from pathlib import Path

from tests.fakes import install_fake_ml_modules, uninstall_fake_ml_modules

install_fake_ml_modules()
from adapters.faiss_retriever import FaissRetriever, RetrievalError  # noqa: E402  (import after fakes are installed)


class BM25AndRRFUnitTests(unittest.TestCase):
    """Pure-python scoring logic: no ML dependency involved at all."""

    def setUp(self):
        self.retriever = FaissRetriever(cache_dir=tempfile.mkdtemp())

    def test_tokenize_lowercases_and_splits_on_word_boundaries(self):
        self.assertEqual(self.retriever._tokenize("Photosynthesis, and Respiration!"),
                          ["photosynthesis", "and", "respiration"])

    def test_bm25_ranks_document_with_more_query_term_matches_first(self):
        self.retriever._documents = [
            "Mitochondria is the powerhouse of the cell",
            "Chloroplasts perform photosynthesis in plants",
            "The cell wall provides structural support",
        ]
        self.retriever._tokens = [self.retriever._tokenize(d) for d in self.retriever._documents]
        self.retriever._document_frequency = self.retriever._build_document_frequency(self.retriever._tokens)

        ranking = self.retriever._bm25_ranking("cell powerhouse mitochondria")
        self.assertEqual(ranking[0], 0)  # the mitochondria document should rank first

    def test_reciprocal_rank_fusion_rewards_agreement_between_rankings(self):
        lexical = [2, 0, 1]
        dense = [0, 2, 1]
        fused = self.retriever._rrf(lexical, dense)
        # Documents 0 and 2 swap the top two ranks between the two rankings (each is
        # #1 in one, #2 in the other), so RRF should score them equally and both
        # strictly above document 1, which is last in both rankings.
        self.assertAlmostEqual(fused[0], fused[2])
        self.assertGreater(fused[0], fused[1])
        self.assertGreater(fused[2], fused[1])

    def test_reciprocal_rank_fusion_favors_a_document_ranked_top_by_both_signals(self):
        lexical = [1, 0, 2]
        dense = [1, 2, 0]
        fused = self.retriever._rrf(lexical, dense)
        best = max(fused, key=fused.get)
        self.assertEqual(best, 1)  # ranked #1 in both lexical and dense rankings

    def test_document_frequency_counts_each_document_once_per_term(self):
        tokens = [["cell", "wall", "cell"], ["cell", "membrane"]]
        frequency = self.retriever._build_document_frequency(tokens)
        self.assertEqual(frequency["cell"], 2)  # appears in both docs, not 3x
        self.assertEqual(frequency["wall"], 1)


class HybridRetrievalIntegrationTests(unittest.TestCase):
    """End-to-end build()/search() using deterministic fake FAISS/embedding backends."""

    def setUp(self):
        self.cache_dir = tempfile.mkdtemp()
        self.retriever = FaissRetriever(cache_dir=self.cache_dir)
        self.documents = [
            "Q: What is mitosis? A: Mitosis is the process of cell division producing two identical daughter cells.",
            "Q: What is photosynthesis? A: Photosynthesis converts light energy into chemical energy in plants.",
            "Q: What is osmosis? A: Osmosis is the movement of water across a semi-permeable membrane.",
        ]

    def tearDown(self):
        shutil.rmtree(self.cache_dir, ignore_errors=True)

    def test_search_returns_requested_top_k_with_cosine_scores(self):
        self.retriever.build(self.documents)
        results = self.retriever.search("How does mitosis divide a cell?", top_k=2)
        self.assertEqual(len(results), 2)
        self.assertIn("index", results[0])
        self.assertIn("score", results[0])

    def test_search_result_reports_signals_agree_flag(self):
        # This exercises the real fake-backed BM25+dense+RRF+rerank pipeline
        # end to end and checks that a "signals_agree" boolean is attached to
        # each result, reflecting whether BM25 and dense independently agreed
        # on the same #1 candidate that the reranker also kept on top.
        self.retriever.build(self.documents)
        results = self.retriever.search("How does mitosis divide a cell?", top_k=3)
        self.assertIn("signals_agree", results[0])
        self.assertIsInstance(results[0]["signals_agree"], bool)

    def test_signals_agree_true_when_bm25_and_dense_independently_pick_the_same_top_document(self):
        self.retriever.build(self.documents)
        # Directly drive the underlying rank lists (bypassing the fake
        # encoder/reranker's specific numbers) to test the agreement logic
        # itself in isolation, the same way test_reciprocal_rank_fusion_*
        # above tests _rrf() in isolation.
        query = "How does mitosis divide a cell?"

        import unittest.mock as mock
        with mock.patch.object(self.retriever, "_bm25_ranking", return_value=[0, 1, 2]), \
             mock.patch.object(self.retriever, "_dense_ranking", return_value=[0, 2, 1]):
            results = self.retriever.search(query, top_k=3)
        self.assertTrue(results[0]["signals_agree"])
        self.assertEqual(results[0]["index"], 0)

    def test_signals_agree_false_when_bm25_and_dense_disagree_on_the_top_document(self):
        self.retriever.build(self.documents)
        query = "How does mitosis divide a cell?"

        import unittest.mock as mock
        with mock.patch.object(self.retriever, "_bm25_ranking", return_value=[0, 1, 2]), \
             mock.patch.object(self.retriever, "_dense_ranking", return_value=[1, 0, 2]):
            results = self.retriever.search(query, top_k=3)
        self.assertFalse(all(r["signals_agree"] for r in results))

    def test_embeddings_are_cached_to_disk_and_reused_on_rebuild(self):
        self.retriever.build(self.documents)
        cached_files = list(Path(self.cache_dir).glob("*.npy"))
        self.assertEqual(len(cached_files), 1)
        mtime_before = cached_files[0].stat().st_mtime_ns

        second_retriever = FaissRetriever(cache_dir=self.cache_dir)
        second_retriever.build(self.documents)
        cached_files_after = list(Path(self.cache_dir).glob("*.npy"))
        self.assertEqual(len(cached_files_after), 1)
        # No new embedding file was written; the cached one was reused verbatim.
        self.assertEqual(cached_files_after[0].stat().st_mtime_ns, mtime_before)

    def test_build_is_a_no_op_when_documents_are_unchanged(self):
        self.retriever.build(self.documents)
        index_before = self.retriever._index
        self.retriever.build(self.documents)
        self.assertIs(self.retriever._index, index_before)

    def test_search_before_build_raises(self):
        with self.assertRaises(RuntimeError):
            self.retriever.search("anything")


class RetrievalScoreValidationTests(unittest.TestCase):
    """Covers the reported NaN-score bug: a checkpoint that fails to load
    correctly (missing/unexpected parameters) must never silently produce
    non-finite embeddings/scores that reach EvaluationService."""

    def setUp(self):
        self.cache_dir = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.cache_dir, ignore_errors=True)

    def test_document_embeddings_are_finite(self):
        import numpy as np

        retriever = FaissRetriever(cache_dir=self.cache_dir)
        documents = ["Question 1\nThis is the first reference answer",
                     "Question 2\nThis is the second reference answer"]
        embeddings = retriever._load_or_encode(documents, "sig-finite-docs")
        self.assertTrue(np.isfinite(embeddings).all())

    def test_query_embeddings_are_finite(self):
        import numpy as np

        retriever = FaissRetriever(cache_dir=self.cache_dir)
        retriever.build(["Question 1\nThis is the first reference answer",
                          "Question 2\nThis is the second reference answer"])
        vector = retriever._get_encoder().encode(["This is the first reference answer"], convert_to_numpy=True)
        self.assertTrue(np.isfinite(vector).all())

    def test_reported_bug_scenario_returns_finite_scores_and_ranks_the_correct_document_first(self):
        # This is exactly the manual repro from the bug report.
        retriever = FaissRetriever(cache_dir=self.cache_dir)
        docs = [
            "Question 1\nThis is the first reference answer",
            "Question 2\nThis is the second reference answer",
            "Question 3\nThis is the third reference answer",
        ]
        retriever.build(docs)
        results = retriever.search("This is the first reference answer", top_k=3)

        self.assertEqual(len(results), 3)
        for result in results:
            self.assertTrue(math.isfinite(result["score"]), f"non-finite score returned: {result}")
        self.assertEqual(results[0]["index"], 0)  # the matching document ranks first

    def test_broken_embedding_checkpoint_raises_retrieval_error_instead_of_producing_nan(self):
        # Simulates the reported jinaai/jina-embeddings-v2-base-en failure mode:
        # a checkpoint that "loads" but yields non-finite embeddings. This must
        # raise clearly rather than silently building a NaN-poisoned index.
        install_fake_ml_modules(broken_embeddings=True)
        self.addCleanup(install_fake_ml_modules)  # restore healthy fakes for later tests
        retriever = FaissRetriever(cache_dir=self.cache_dir)
        with self.assertRaises(RetrievalError):
            retriever.build(["Question 1\nThis is the first reference answer",
                              "Question 2\nThis is the second reference answer"])

    def test_non_finite_reranker_output_falls_back_safely_to_finite_fused_scores(self):
        install_fake_ml_modules(broken_reranker=True)
        self.addCleanup(install_fake_ml_modules)  # restore healthy fakes for later tests
        retriever = FaissRetriever(cache_dir=self.cache_dir)
        docs = [
            "Question 1\nThis is the first reference answer",
            "Question 2\nThis is the second reference answer",
            "Question 3\nThis is the third reference answer",
        ]
        retriever.build(docs)
        # >=2 candidates so the reranker path (not the len(candidates) < 2 shortcut) is exercised.
        results = retriever.search("This is the first reference answer", top_k=3)
        self.assertEqual(len(results), 3)
        for result in results:
            self.assertTrue(math.isfinite(result["score"]), f"non-finite score returned: {result}")

    def test_old_jina_cache_entries_are_not_reused_by_the_new_model(self):
        import hashlib
        import numpy as np

        documents = ["Question 1\nThis is the first reference answer",
                     "Question 2\nThis is the second reference answer"]
        signature = hashlib.sha256("\0".join(documents).encode("utf-8")).hexdigest()

        # Plant a stale cache file exactly as the old jinaai/jina-embeddings-v2-base-en
        # integration would have written it: keyed by the OLD model's cache hash,
        # filled with NaNs (reproducing the reported broken-checkpoint symptom).
        old_model_key = hashlib.sha256(b"jinaai/jina-embeddings-v2-base-en").hexdigest()[:12]
        cache_dir = Path(self.cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        stale_cache_path = cache_dir / f"{signature}_{old_model_key}.npy"
        np.save(stale_cache_path, np.full((2, 16), np.nan, dtype="float32"))

        retriever = FaissRetriever(cache_dir=self.cache_dir)
        # The retriever's own cache key is derived from the *current* EMBEDDING_MODEL
        # (sentence-transformers/all-MiniLM-L6-v2), which differs from old_model_key,
        # so the stale file is never even looked at.
        self.assertNotEqual(retriever._model_cache_key(), old_model_key)

        retriever.build(documents)
        results = retriever.search("This is the first reference answer", top_k=2)
        for result in results:
            self.assertTrue(math.isfinite(result["score"]))

        # The stale file is left untouched (proving it was ignored, not mutated/reused)...
        self.assertTrue(stale_cache_path.exists())
        reloaded_stale = np.load(stale_cache_path)
        self.assertTrue(np.isnan(reloaded_stale).all())
        # ...and a new cache file was written under the current model's own key.
        new_cache_path = cache_dir / f"{signature}_{retriever._model_cache_key()}.npy"
        self.assertTrue(new_cache_path.exists())
        self.assertTrue(np.isfinite(np.load(new_cache_path)).all())

    def test_corrupted_same_key_cache_file_is_discarded_and_rebuilt_not_reused(self):
        # Defense in depth: even if a cache file under the *current* model's key
        # somehow contains non-finite values (e.g. disk corruption, or a previous
        # run that wrote bad data before this validation existed), it must be
        # rebuilt rather than silently reused.
        import numpy as np

        retriever = FaissRetriever(cache_dir=self.cache_dir)
        documents = ["Question 1\nThis is the first reference answer",
                     "Question 2\nThis is the second reference answer"]
        signature_path = retriever._cache_dir
        signature_path.mkdir(parents=True, exist_ok=True)
        import hashlib
        signature = hashlib.sha256("\0".join(documents).encode("utf-8")).hexdigest()
        cache_path = signature_path / f"{signature}_{retriever._model_cache_key()}.npy"
        np.save(cache_path, np.full((2, 16), np.inf, dtype="float32"))

        embeddings = retriever._load_or_encode(documents, signature)
        self.assertTrue(np.isfinite(embeddings).all())


def tearDownModule():
    uninstall_fake_ml_modules()


if __name__ == "__main__":
    unittest.main()
