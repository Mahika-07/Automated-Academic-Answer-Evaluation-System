import unittest

from core.grading import GradingEngine, RubricValidationError
from core.ref_converter import parse_reference_text


def _engine():
    return object.__new__(GradingEngine)


class ReferenceParsingDoesNotFabricateMarksTests(unittest.TestCase):
    def test_question_with_explicit_marks_keeps_its_real_allocation(self):
        text = "1. Explain digestion. (3 marks)\nAny three from: enzymes; surface area; peristalsis"
        reference_dict = parse_reference_text(text)
        questions = list(reference_dict)
        self.assertEqual(len(questions), 1)
        self.assertIn("(3 marks)", questions[0])

    def test_question_with_no_mark_allocation_is_preserved_without_inventing_marks(self):
        # No "(N marks)" anywhere in the source line -- previously this silently
        # became "... (5 marks)". It must not now, or ever again.
        text = "1. Explain digestion.\nAny three from: enzymes; surface area; peristalsis"
        reference_dict = parse_reference_text(text)
        questions = list(reference_dict)
        self.assertEqual(len(questions), 1)
        self.assertNotIn("5 marks", questions[0])
        self.assertNotIn("marks", questions[0].lower())
        self.assertEqual(questions[0].strip(), "Explain digestion.")

    def test_no_mark_allocation_question_fails_rubric_validation_instead_of_grading(self):
        # End-to-end: a reference question parsed without a mark allocation must
        # be refused by GradingEngine, not silently graded out of a fabricated
        # rubric maximum.
        text = "1. Explain digestion.\nAny three from: enzymes; surface area; peristalsis"
        reference_dict = parse_reference_text(text)
        question_text = list(reference_dict)[0]

        engine = _engine()
        with self.assertRaises(RubricValidationError):
            engine.detect_mark_allocation(question_text)
        with self.assertRaises(RubricValidationError):
            engine.build_rubric(question_text, list(reference_dict.values())[0])


if __name__ == "__main__":
    unittest.main()
