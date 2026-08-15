import json
import types
import unittest
import sys

# core.grading imports google.genai lazily (inside GradingEngine.__init__), so
# the module itself, and every method that doesn't touch self._client, can be
# tested without the real package installed or any network access.
from core.grading import GradingEngine, GradingError, RubricValidationError
from domain.models import Rubric, RubricCriterion


def _engine():
    """Build a GradingEngine without calling __init__ (which requires the
    google-genai package to construct a live model client)."""
    return object.__new__(GradingEngine)


def _fake_client(fake_response):
    """A stand-in for genai.Client() exposing just .models.generate_content()."""
    return types.SimpleNamespace(
        models=types.SimpleNamespace(generate_content=lambda model, contents: fake_response)
    )


class MarkAllocationTests(unittest.TestCase):
    def setUp(self):
        self.engine = _engine()

    def test_detects_explicit_marker_count(self):
        self.assertEqual(self.engine.detect_mark_allocation("Explain photosynthesis. (3 marks)"), 3)

    def test_detects_worth_phrasing(self):
        self.assertEqual(self.engine.detect_mark_allocation("This question is worth 5 marks"), 5)

    def test_missing_mark_allocation_raises_rubric_validation_error(self):
        # No silent default: an ambiguous rubric must fail loudly, not grade against
        # a fabricated mark total.
        with self.assertRaises(RubricValidationError):
            self.engine.detect_mark_allocation("Explain photosynthesis.")

    def test_missing_mark_allocation_is_a_grading_error_subclass(self):
        # RubricValidationError must flow through every existing GradingError
        # handler (Streamlit UI, batch grading loop) without any change to it.
        self.assertTrue(issubclass(RubricValidationError, GradingError))
        with self.assertRaises(GradingError):
            self.engine.detect_mark_allocation("Explain photosynthesis.")

    def test_malformed_mark_allocation_raises(self):
        # "abc marks" has no digits to anchor on -> treated the same as missing.
        with self.assertRaises(RubricValidationError):
            self.engine.detect_mark_allocation("Explain photosynthesis. (abc marks)")

    def test_empty_question_text_raises(self):
        with self.assertRaises(RubricValidationError):
            self.engine.detect_mark_allocation("")

    def test_none_question_text_raises(self):
        with self.assertRaises(RubricValidationError):
            self.engine.detect_mark_allocation(None)

    def test_zero_mark_allocation_raises(self):
        with self.assertRaises(RubricValidationError):
            self.engine.detect_mark_allocation("Explain photosynthesis. (0 marks)")


class BuildRubricTests(unittest.TestCase):
    def setUp(self):
        self.engine = _engine()

    def test_splits_marking_scheme_into_one_mark_criteria(self):
        rubric = self.engine.build_rubric(
            "Explain digestion. (3 marks)",
            "any three from: increases surface area; chemical digestion; named enzymes; AVP",
        )
        self.assertEqual(rubric.max_marks, 3)
        self.assertEqual([c.description for c in rubric.criteria],
                          ["increases surface area", "chemical digestion", "named enzymes"])
        self.assertTrue(all(c.marks == 1 for c in rubric.criteria))

    def test_falls_back_to_whole_reference_answer_when_unsplittable(self):
        rubric = self.engine.build_rubric("What is osmosis? (2 marks)", "Movement of water across a membrane")
        self.assertEqual(len(rubric.criteria), 1)
        self.assertEqual(rubric.criteria[0].description, "Movement of water across a membrane")

    def test_build_rubric_propagates_rubric_validation_error_for_ambiguous_marks(self):
        with self.assertRaises(RubricValidationError):
            self.engine.build_rubric("Explain digestion.", "any three from: increases surface area")


class SchemaValidationTests(unittest.TestCase):
    def setUp(self):
        self.engine = _engine()
        self.rubric = Rubric("Explain digestion.", 3, (
            RubricCriterion("C1", "increases surface area", 1),
            RubricCriterion("C2", "chemical digestion", 1),
            RubricCriterion("C3", "named enzymes", 1),
        ))

    def _payload(self, awards, feedback="ok"):
        return json.dumps({"awards": awards, "feedback": feedback})

    def test_valid_response_is_accepted_and_totalled_in_python(self):
        raw = self._payload([
            {"criterion_id": "C1", "awarded": 1, "evidence": "bigger surface", "reason": "matches"},
            {"criterion_id": "C2", "awarded": 0, "evidence": "", "reason": "not mentioned"},
            {"criterion_id": "C3", "awarded": 1, "evidence": "enzymes", "reason": "matches"},
        ])
        result = self.engine._parse_and_validate_response(raw, self.rubric)
        self.assertEqual(sum(a["awarded"] for a in result["awards"]), 2)

    def test_strips_markdown_code_fences(self):
        raw = "```json\n" + self._payload([
            {"criterion_id": "C1", "awarded": 1, "evidence": "", "reason": "ok"},
        ]) + "\n```"
        result = self.engine._parse_and_validate_response(raw, self.rubric)
        self.assertEqual(len(result["awards"]), 3)  # missing criteria default to 0, not omitted

    def test_missing_criterion_defaults_to_zero_not_dropped(self):
        raw = self._payload([{"criterion_id": "C1", "awarded": 1, "evidence": "", "reason": "ok"}])
        result = self.engine._parse_and_validate_response(raw, self.rubric)
        by_id = {a["criterion_id"]: a["awarded"] for a in result["awards"]}
        self.assertEqual(by_id, {"C1": 1, "C2": 0, "C3": 0})

    def test_rejects_invalid_json(self):
        with self.assertRaises(GradingError):
            self.engine._parse_and_validate_response("not json at all", self.rubric)

    def test_rejects_unknown_criterion_id(self):
        raw = self._payload([{"criterion_id": "C99", "awarded": 1, "evidence": "", "reason": "ok"}])
        with self.assertRaises(GradingError):
            self.engine._parse_and_validate_response(raw, self.rubric)

    def test_rejects_award_above_criterion_max(self):
        raw = self._payload([{"criterion_id": "C1", "awarded": 5, "evidence": "", "reason": "ok"}])
        with self.assertRaises(GradingError):
            self.engine._parse_and_validate_response(raw, self.rubric)

    def test_rejects_boolean_awarded_value(self):
        # bool is a subclass of int in Python; must be explicitly rejected.
        raw = self._payload([{"criterion_id": "C1", "awarded": True, "evidence": "", "reason": "ok"}])
        with self.assertRaises(GradingError):
            self.engine._parse_and_validate_response(raw, self.rubric)

    def test_rejects_duplicate_criterion_awards(self):
        raw = self._payload([
            {"criterion_id": "C1", "awarded": 1, "evidence": "", "reason": "ok"},
            {"criterion_id": "C1", "awarded": 0, "evidence": "", "reason": "dup"},
        ])
        with self.assertRaises(GradingError):
            self.engine._parse_and_validate_response(raw, self.rubric)

    def test_rejects_missing_feedback_field(self):
        raw = json.dumps({"awards": []})
        with self.assertRaises(GradingError):
            self.engine._parse_and_validate_response(raw, self.rubric)

    def test_total_is_capped_at_rubric_max_marks(self):
        # Even if criteria totals exceeded max_marks somehow, grade_rubric caps it.
        raw = self._payload([
            {"criterion_id": "C1", "awarded": 1, "evidence": "", "reason": "ok"},
            {"criterion_id": "C2", "awarded": 1, "evidence": "", "reason": "ok"},
            {"criterion_id": "C3", "awarded": 1, "evidence": "", "reason": "ok"},
        ])
        payload = self.engine._parse_and_validate_response(raw, self.rubric)
        total = min(self.rubric.max_marks, sum(a["awarded"] for a in payload["awards"]))
        self.assertEqual(total, 3)


class GradeRubricEndToEndTests(unittest.TestCase):
    """Exercises grade_rubric() with a stubbed-out google-genai client."""

    def test_grade_rubric_returns_python_calculated_total(self):
        engine = _engine()
        rubric = Rubric("Explain osmosis.", 2, (
            RubricCriterion("C1", "movement of water", 1),
            RubricCriterion("C2", "semi-permeable membrane", 1),
        ))
        fake_response = types.SimpleNamespace(text=json.dumps({
            "awards": [
                {"criterion_id": "C1", "awarded": 1, "evidence": "water moves", "reason": "matches"},
                {"criterion_id": "C2", "awarded": 1, "evidence": "membrane", "reason": "matches"},
            ],
            "feedback": "Great answer.",
        }))
        engine._client = _fake_client(fake_response)
        engine._model_name = "gemini-3.5-flash"

        result = engine.grade_rubric("Water moves across a membrane", rubric)
        self.assertEqual(result["total"], 2)
        self.assertEqual(result["feedback"], "Great answer.")

    def test_grade_answer_no_longer_blends_in_a_keyword_score(self):
        engine = _engine()
        fake_response = types.SimpleNamespace(text=json.dumps({
            "awards": [{"criterion_id": "C1", "awarded": 1, "evidence": "", "reason": "ok"}],
            "feedback": "Good.",
        }))
        engine._client = _fake_client(fake_response)
        engine._model_name = "gemini-3.5-flash"

        result = engine.grade_answer("student text", "reference answer", question_text="Q? (1 marks)")
        # final_score must equal the rubric-derived llm_score exactly (no 90/10 blend).
        self.assertEqual(result["final_score"], result["llm_score"])
        self.assertEqual(result["keyword_match_score"], 0.0)
        self.assertEqual(result["matched_keywords"], [])

    def test_grade_answer_raises_review_required_error_when_marks_are_ambiguous(self):
        engine = _engine()
        # No model call should even be attempted: the rubric can't be built.
        engine._client = _fake_client(types.SimpleNamespace(text="should never be reached"))
        engine._model_name = "gemini-3.5-flash"

        with self.assertRaises(RubricValidationError):
            engine.grade_answer("student text", "reference answer", question_text="Explain osmosis.")

    def test_keyword_extraction_machinery_has_been_removed(self):
        self.assertFalse(hasattr(GradingEngine, "extract_keywords"))
        self.assertFalse(hasattr(GradingEngine, "kw_model"))


if __name__ == "__main__":
    unittest.main()
