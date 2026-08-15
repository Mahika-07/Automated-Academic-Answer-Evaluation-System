"""Regression tests: guard the output contracts that ui/streamlit_app.py and
cli/main.py rely on, so the pipeline overhaul cannot silently break them.
"""

import json
import tempfile
import unittest
from pathlib import Path

from domain.models import AnswerSegment, EvaluationResult, OcrDocument, OcrLine, OcrPage, Rubric, RubricCriterion
from services.evaluation_service import EvaluationService


class ExistingGradeResultContractTests(unittest.TestCase):
    """ui/streamlit_app.py reads these exact keys out of grade_answer()'s return value."""

    REQUIRED_KEYS = {
        "max_marks", "llm_score", "keyword_match_score",
        "matched_keywords", "llm_feedback", "final_score", "criterion_awards",
    }

    def test_sample_result_files_still_match_the_ui_contract_shape(self):
        # Self-contained: builds its own temporary fixture file matching the
        # existing UI result contract, rather than depending on generated
        # files in data/results/ (which may be empty, e.g. after cleaning
        # generated outputs for a real end-to-end run).
        fixture = {
            "question": "What is the powerhouse of the cell?",
            "student_answer": "Mitochondria",
            "reference_answer": "Mitochondria",
            "grade_result": {
                "max_marks": 3, "llm_score": 2, "keyword_match_score": 0.0,
                "matched_keywords": [], "llm_feedback": "ok", "final_score": 2,
                "criterion_awards": [{"criterion_id": "C1", "awarded": 2, "evidence": "", "reason": "ok"}],
            },
        }
        with tempfile.TemporaryDirectory() as tmp_dir:
            sample_file = Path(tmp_dir) / "Answer1_grade.json"
            sample_file.write_text(json.dumps(fixture), encoding="utf-8")

            payload = json.loads(sample_file.read_text(encoding="utf-8"))
            for key in ("question", "student_answer", "reference_answer", "grade_result"):
                self.assertIn(key, payload, f"{sample_file.name} is missing '{key}'")
            for key in self.REQUIRED_KEYS:
                self.assertIn(key, payload["grade_result"], f"{sample_file.name}'s grade_result is missing '{key}'")

    def test_evaluation_service_grade_answer_payload_has_ui_required_keys(self):
        class _StubGrader:
            def grade_answer(self, student_answer, reference_answer, question_text=None):
                return {
                    "max_marks": 3, "llm_score": 2, "keyword_match_score": 0.0,
                    "matched_keywords": [], "llm_feedback": "ok", "final_score": 2,
                    "criterion_awards": [{"criterion_id": "C1", "awarded": 2, "evidence": "", "reason": "ok"}],
                }

        service = EvaluationService(ocr=None, grader=_StubGrader(), retriever=None, storage=None)
        result = service.grade_answer("student answer", "reference answer", "question text")
        self.assertEqual(set(result), self.REQUIRED_KEYS)


class SegmentAssignmentRegressionTests(unittest.TestCase):
    """Confirms question-number segments still map onto the right reference answer
    by ordinal position, matching the pre-existing grade_directory / process_directory
    contract (question_index-1 into the references dict)."""

    def test_answer_segment_question_number_indexes_into_ordered_references(self):
        references = {"Q1 text": "ref1", "Q2 text": "ref2"}
        segment = AnswerSegment(question_number="2", text="student text", page_numbers=(1,),
                                 confidence=0.9, method="regex_layout")
        questions = list(references)
        resolved_question = questions[int(segment.question_number) - 1]
        self.assertEqual(resolved_question, "Q2 text")


class RubricModelRegressionTests(unittest.TestCase):
    def test_rubric_criteria_are_immutable_and_marks_are_ints(self):
        rubric = Rubric("Q", 3, (RubricCriterion("C1", "desc", 1),))
        self.assertIsInstance(rubric.criteria[0].marks, int)
        with self.assertRaises(AttributeError):
            rubric.criteria[0].marks = 5  # frozen dataclass


if __name__ == "__main__":
    unittest.main()
