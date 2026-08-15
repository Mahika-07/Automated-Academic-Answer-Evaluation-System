import tempfile
import unittest

from domain.models import MatchResult
from services.evaluation_service import EvaluationService


class _FakeRetriever:
    """Minimal stand-in for the hybrid retriever: returns whatever ranked
    result list the test configures, so match_reference's plumbing (asking
    for top-2 and building MatchResult's runner-up fields) is exercised
    without touching real BM25/dense/RRF/cross-encoder code."""

    def __init__(self, result=None):
        self._result = result if result is not None else []
        self.requested_top_k = None

    def build(self, documents):
        pass

    def search(self, query, top_k=1):
        self.requested_top_k = top_k
        return self._result[:top_k]


class MatchReferencePopulatesRunnerUpTests(unittest.TestCase):
    def test_match_reference_requests_top_2_and_populates_runner_up_fields(self):
        retriever = _FakeRetriever(result=[
            {"index": 0, "chunk": "Q1 doc", "score": 8.25},
            {"index": 1, "chunk": "Q2 doc", "score": 3.24},
        ])
        service = EvaluationService(ocr=None, grader=None, retriever=retriever, storage=None)
        references = {"Q1": "ref1", "Q2": "ref2", "Q3": "ref3"}

        match = service.match_reference("student answer text", references)

        self.assertEqual(retriever.requested_top_k, 2)
        self.assertEqual(match.question, "Q1")
        self.assertEqual(match.score, 8.25)
        self.assertEqual(match.runner_up_question, "Q2")
        self.assertEqual(match.runner_up_score, 3.24)

    def test_match_reference_with_single_reference_question_requests_only_top_1(self):
        retriever = _FakeRetriever(result=[{"index": 0, "chunk": "Only Q", "score": 1.0}])
        service = EvaluationService(ocr=None, grader=None, retriever=retriever, storage=None)
        references = {"Only Q": "ref"}

        match = service.match_reference("student answer text", references)

        self.assertEqual(retriever.requested_top_k, 1)
        self.assertEqual(match.question, "Only Q")
        self.assertIsNone(match.runner_up_score)


class AcceptanceMarginLogicTests(unittest.TestCase):
    """Fix: multiple reference questions with a clear top retrieval candidate
    should be auto-accepted using either (a) a rank-based cross-signal
    agreement between BM25 and dense retrieval, or (b) a top-1 vs top-2 margin
    from the EXISTING retrieval evidence, instead of always requiring
    --force_match."""

    def test_single_reference_question_is_auto_accepted_without_a_score_threshold(self):
        match = MatchResult("Only question?", 0.0001)
        accepted = EvaluationService._accept_retrieval_match(match, ["Only question?"], force_match=False)
        self.assertEqual(accepted, "Only question?")

    def test_multiple_questions_with_clear_top_candidate_is_auto_accepted(self):
        # Mirrors the real Answer1 BM25 evidence from the diagnostic: Q1=8.25
        # clearly separated from the runner-up Q2=3.24 (margin ~0.44).
        match = MatchResult("Q1", 8.250614060468616, runner_up_question="Q2", runner_up_score=3.237030172150286)
        accepted = EvaluationService._accept_retrieval_match(match, ["Q1", "Q2", "Q3"], force_match=False)
        self.assertEqual(accepted, "Q1")

    def test_multiple_questions_with_ambiguous_candidates_is_left_unresolved(self):
        # Top-1 and top-2 are nearly tied (margin well under the 0.2 threshold)
        # AND the independent BM25/dense signals do not agree (default
        # signals_agree=False): genuinely ambiguous, so it must be left for
        # review, not guessed at.
        match = MatchResult("Q1", 1.00, runner_up_question="Q2", runner_up_score=0.95)
        accepted = EvaluationService._accept_retrieval_match(match, ["Q1", "Q2", "Q3"], force_match=False)
        self.assertIsNone(accepted)

    def test_high_absolute_score_without_margin_evidence_is_still_left_unresolved(self):
        # A "high" raw score (e.g. an RRF value) is not, by itself, a
        # calibrated confidence value. Without runner-up evidence to compute
        # a margin against, and without cross-signal agreement, the match
        # must stay unresolved even though 0.95 might look confident in
        # isolation.
        match = MatchResult("Question A", 0.95)
        accepted = EvaluationService._accept_retrieval_match(match, ["Question A", "Question B"], force_match=False)
        self.assertIsNone(accepted)

    def test_tiny_rrf_style_scores_are_judged_on_relative_margin_not_absolute_value(self):
        # Both scores are individually "small" (e.g. RRF fusion scores around
        # 0.03), but one clearly leads the other in relative terms, so it's
        # still a safe auto-accept -- proving 0.03 is not read as "3%".
        match = MatchResult("Q1", 0.03278688524590164, runner_up_question="Q2", runner_up_score=0.016)
        accepted = EvaluationService._accept_retrieval_match(match, ["Q1", "Q2", "Q3"], force_match=False)
        self.assertEqual(accepted, "Q1")

    def test_force_match_true_accepts_even_an_ambiguous_top_candidate(self):
        match = MatchResult("Question A", 0.01, runner_up_question="Question B", runner_up_score=0.0099)
        accepted = EvaluationService._accept_retrieval_match(match, ["Question A", "Question B"], force_match=True)
        self.assertEqual(accepted, "Question A")

    def test_no_candidate_match_is_unresolved_regardless_of_cardinality(self):
        match = MatchResult(None, 0.0)
        self.assertIsNone(EvaluationService._accept_retrieval_match(match, ["Only question?"], force_match=False))

    def test_real_dataset_bm25_evidence_accepts_all_three_answers(self):
        """Uses the ACTUAL BM25 scores captured by tests/diagnose_retrieval.py
        against the real Sample_Qns.json + Answer{1,2,3}_ocr.json dataset
        (final retrieval stage scores, not fabricated), confirming the
        desired Answer1->Q1, Answer2->Q2, Answer3->Q3 behavior end to end
        through the acceptance logic."""
        questions = ["Q1", "Q2", "Q3"]

        answer1 = MatchResult("Q1", 8.250614060468616, runner_up_question="Q2", runner_up_score=3.237030172150286)
        answer2 = MatchResult("Q2", 26.091696845181747, runner_up_question="Q3", runner_up_score=11.588737637423328)
        answer3 = MatchResult("Q3", 37.101249044257074, runner_up_question="Q2", runner_up_score=9.721610341296975)

        self.assertEqual(EvaluationService._accept_retrieval_match(answer1, questions, force_match=False), "Q1")
        self.assertEqual(EvaluationService._accept_retrieval_match(answer2, questions, force_match=False), "Q2")
        self.assertEqual(EvaluationService._accept_retrieval_match(answer3, questions, force_match=False), "Q3")


class SignalsAgreeAcceptanceTests(unittest.TestCase):
    """Regression coverage for the reported real-pipeline bug: for a small
    (3-question) reference set, RRF fusion scores/cross-encoder logits are
    naturally compressed into a narrow numeric band even when BM25 and dense
    retrieval unanimously agree on the correct question, so the top-1 vs
    top-2 *magnitude* margin alone can stay under MIN_RETRIEVAL_MARGIN_RATIO
    despite there being a genuinely clear winner. `signals_agree` fixes this
    by using rank/order agreement -- which needs no score calibration at all
    -- as an additional, independent acceptance path."""

    def test_multiple_questions_clear_top_candidate_via_signals_agree_is_auto_accepted(self):
        # Reproduces the reported real-pipeline symptom: near-identical, tiny
        # absolute scores (~0.03) with an unhelpfully small margin, but BM25
        # and dense retrieval independently and unanimously picked the same
        # top document, and the reranker did not override that consensus.
        match = MatchResult(
            "Q1", 0.03278688524590164, runner_up_question="Q2", runner_up_score=0.03225806451612903,
            signals_agree=True,
        )
        accepted = EvaluationService._accept_retrieval_match(match, ["Q1", "Q2", "Q3"], force_match=False)
        self.assertEqual(accepted, "Q1")

    def test_ambiguous_candidate_without_signal_agreement_is_still_rejected(self):
        # Same tiny/flat scores as above, but this time BM25 and dense did
        # NOT agree on the top candidate (signals_agree=False, the default) --
        # a genuinely ambiguous case must still be left for manual review.
        match = MatchResult(
            "Q1", 0.03278688524590164, runner_up_question="Q2", runner_up_score=0.03225806451612903,
        )
        accepted = EvaluationService._accept_retrieval_match(match, ["Q1", "Q2", "Q3"], force_match=False)
        self.assertIsNone(accepted)

    def test_signals_agree_alone_is_sufficient_even_with_no_runner_up_evidence_at_all(self):
        match = MatchResult("Q1", 0.03, signals_agree=True)
        accepted = EvaluationService._accept_retrieval_match(match, ["Q1", "Q2", "Q3"], force_match=False)
        self.assertEqual(accepted, "Q1")

    def test_selected_question_index_is_correct_end_to_end_through_match_reference(self):
        """Full path: FaissRetriever (real BM25/RRF/rerank code, deterministic
        fakes for the ML-backed encoder/reranker) -> EvaluationService
        .match_reference() -> _accept_retrieval_match(), confirming the
        SELECTED QUESTION's index/text is the correct one, not merely that
        "some" question was accepted.

        Installs the same shared deterministic ML fakes that
        tests/test_hybrid_retrieval.py installs at module-import time (and
        does not uninstall them here -- sys.modules-level fakes are shared
        process-wide across the whole `unittest discover` run, exactly as
        test_hybrid_retrieval's own module already relies on; uninstalling
        mid-suite would break sibling test modules that assume the fakes
        stay installed until the suite's own tearDownModule).
        """
        from tests.fakes import install_fake_ml_modules
        install_fake_ml_modules()

        from adapters.faiss_retriever import FaissRetriever

        retriever = FaissRetriever(cache_dir=tempfile.mkdtemp())
        references = {
            "Q1: What is mitosis?": "Mitosis is the process of cell division producing two identical daughter cells.",
            "Q2: What is photosynthesis?": "Photosynthesis converts light energy into chemical energy in plants.",
            "Q3: What is osmosis?": "Osmosis is the movement of water across a semi-permeable membrane.",
        }
        service = EvaluationService(ocr=None, grader=None, retriever=retriever, storage=None)
        match = service.match_reference("Explain how mitosis divides one cell into two identical cells.", references)
        questions = list(references)
        accepted = EvaluationService._accept_retrieval_match(match, questions, force_match=False)
        self.assertEqual(accepted, questions[0])


if __name__ == "__main__":
    unittest.main()
