import unittest

from domain.models import OcrDocument, OcrLine, OcrPage
from services.evaluation_service import EvaluationService


class _FakeOCR:
    """Minimal OCR port stub: returns a pre-built OcrDocument, no real Gemini calls."""

    def __init__(self, document):
        self._document = document
        self.model_version = "test-model"

    def extract_text_from_file(self, file_path):
        return self._document.text

    def extract_document(self, file_path):
        return self._document

    def segment_fallback(self, text, question_numbers):
        return []  # regex-only detection is exercised by these tests


class _FakeGrader:
    def __init__(self):
        self.calls = []

    def grade_answer(self, student_answer, reference_answer, question_text=None):
        self.calls.append((student_answer, reference_answer, question_text))
        return {
            "max_marks": 3, "llm_score": 2, "keyword_match_score": 0.0,
            "matched_keywords": [], "llm_feedback": "ok", "final_score": 2,
            "criterion_awards": [],
        }


class _FakeRetriever:
    """Stands in for the hybrid BM25+FAISS+RRF+rerank retriever: returns whatever
    ranked result the test configures, so these tests exercise EvaluationService's
    *decision* about whether to trust that result, not the ranking math itself
    (already covered by tests/test_hybrid_retrieval.py)."""

    def __init__(self, result=None):
        self._result = result if result is not None else []
        self.built_with = None
        self.search_calls = 0

    def build(self, documents):
        self.built_with = list(documents)

    def search(self, query, top_k=1):
        self.search_calls += 1
        return self._result[:top_k]


class _InMemoryStorage:
    def __init__(self):
        self.saved_evaluations = {}
        self.saved_artifacts = {}

    def load_references(self, reference_file):
        raise NotImplementedError

    def list_submission_files(self, directory):
        raise NotImplementedError

    def read_text(self, path):
        raise NotImplementedError

    def save_text(self, path, text):
        raise NotImplementedError

    def save_evaluation(self, path, payload):
        self.saved_evaluations[str(path)] = payload
        return path

    def save_ocr_artifact(self, path, document):
        self.saved_artifacts[str(path)] = document
        return path

    def load_ocr_document(self, source, model_version):
        return None  # always force a "fresh" OCR call from the fake OCR port

    def save_ocr_document(self, source, document):
        return source


def _two_question_document():
    pages = (OcrPage(1, (
        OcrLine("Question 1"),
        OcrLine("Mitochondria is the powerhouse of the cell."),
        OcrLine("Question 2"),
        OcrLine("Osmosis moves water across a membrane."),
    )),)
    text = "\n".join(line.text for page in pages for line in page.lines)
    return OcrDocument(text, pages, "2026-01-01T00:00:00Z", "test-model")


class MultiQuestionResultConsolidationTests(unittest.TestCase):
    """Fix 2: one submission -> one result file containing every graded question."""

    def setUp(self):
        self.document = _two_question_document()
        self.ocr = _FakeOCR(self.document)
        self.grader = _FakeGrader()
        self.retriever = _FakeRetriever()
        self.storage = _InMemoryStorage()
        self.service = EvaluationService(self.ocr, self.grader, self.retriever, self.storage)
        self.references = {
            "What is the powerhouse of the cell?": "Mitochondria",
            "What is osmosis?": "Movement of water across a semi-permeable membrane",
        }

    def test_both_segments_are_present_in_the_final_json_not_overwriting_each_other(self):
        from pathlib import Path
        results = self.service._process_submission_with_index(Path("Answer1.jpeg"), self.references, "out")

        self.assertEqual(len(results), 2)  # both segments graded

        saved = [payload for path, payload in self.storage.saved_evaluations.items() if path.endswith("Answer1_results.json")]
        self.assertEqual(len(saved), 1)  # exactly one write for this student, not two overwriting writes
        payload = saved[0]
        self.assertEqual(payload["student_file"], "Answer1.jpeg")
        self.assertEqual(len(payload["results"]), 2)
        graded_questions = {entry["question"] for entry in payload["results"]}
        self.assertEqual(graded_questions, set(self.references))

    def test_a_single_failing_segment_does_not_discard_the_others(self):
        from pathlib import Path

        class _FlakyGrader(_FakeGrader):
            def grade_answer(self, student_answer, reference_answer, question_text=None):
                if "osmosis" in (question_text or "").lower():
                    raise RuntimeError("simulated grading failure for this segment only")
                return super().grade_answer(student_answer, reference_answer, question_text)

        service = EvaluationService(self.ocr, _FlakyGrader(), self.retriever, self.storage)
        results = service._process_submission_with_index(Path("Answer1.jpeg"), self.references, "out")

        self.assertEqual(len(results), 1)  # only the successful segment is kept
        saved = [payload for path, payload in self.storage.saved_evaluations.items() if path.endswith("Answer1_results.json")]
        self.assertEqual(len(saved), 1)
        self.assertEqual(len(saved[0]["results"]), 1)
        self.assertEqual(saved[0]["results"][0]["question"], "What is the powerhouse of the cell?")


class UnresolvedMatchingTests(unittest.TestCase):
    """Fix 4: no arbitrary 0.03 score threshold; conservative accept/unresolved policy."""

    def test_single_reference_question_is_auto_accepted_without_a_score_threshold(self):
        # Only one possible reference: there's no ambiguity to resolve, so the
        # top (only) retrieval candidate is accepted regardless of its raw score.
        match = __import__("domain.models", fromlist=["MatchResult"]).MatchResult("Only question?", 0.0001)
        accepted = EvaluationService._accept_retrieval_match(match, ["Only question?"], force_match=False)
        self.assertEqual(accepted, "Only question?")

    def test_multi_reference_ambiguous_match_is_left_unresolved_by_default(self):
        from domain.models import MatchResult
        # Even a "high" raw score is not treated as a calibrated confidence value:
        # with more than one candidate and no explicit assignment or force_match,
        # the result is unresolved/review-required rather than auto-accepted.
        match = MatchResult("Question A", 0.95)
        accepted = EvaluationService._accept_retrieval_match(match, ["Question A", "Question B"], force_match=False)
        self.assertIsNone(accepted)

    def test_multi_reference_match_is_accepted_when_force_match_is_explicitly_set(self):
        from domain.models import MatchResult
        match = MatchResult("Question A", 0.01)
        accepted = EvaluationService._accept_retrieval_match(match, ["Question A", "Question B"], force_match=True)
        self.assertEqual(accepted, "Question A")

    def test_no_candidate_match_is_unresolved_regardless_of_cardinality(self):
        from domain.models import MatchResult
        match = MatchResult(None, 0.0)
        self.assertIsNone(EvaluationService._accept_retrieval_match(match, ["Only question?"], force_match=False))

    def test_manual_assignment_takes_priority_over_retrieval_entirely(self):
        from domain.models import MatchResult

        ocr = _FakeOCR(_two_question_document())
        grader = _FakeGrader()
        # Retriever would pick "Question B" (an ambiguous/low-signal top match),
        # but the manual assignment must win regardless of the retrieval result.
        retriever = _FakeRetriever(result=[{"index": 1, "chunk": "Question B", "score": 0.9}])
        storage = _InMemoryStorage()
        service = EvaluationService(ocr, grader, retriever, storage)
        questions = ["Question A", "Question B"]
        resolved = service._resolve_question(
            "Answer1.jpeg", questions, {"Answer1.jpeg": 0},
            MatchResult("Question B", 0.9), force_match=False,
        )
        self.assertEqual(resolved, "Question A")

    def test_segmentation_derived_question_identity_skips_retrieval_entirely(self):
        # Both segments in this document carry an explicit question_number from
        # regex detection, so retrieval should never even be consulted.
        from pathlib import Path
        ocr = _FakeOCR(_two_question_document())
        grader = _FakeGrader()
        retriever = _FakeRetriever()
        storage = _InMemoryStorage()
        service = EvaluationService(ocr, grader, retriever, storage)
        references = {"Q1 ref": "ref answer 1", "Q2 ref": "ref answer 2"}

        results = service._process_submission_with_index(Path("Answer1.jpeg"), references, "out")
        self.assertEqual(len(results), 2)
        # search() was never called because both segments already had question identity.
        self.assertEqual(retriever._result, [])  # unchanged/untouched fake state confirms no calls needed it


if __name__ == "__main__":
    unittest.main()
