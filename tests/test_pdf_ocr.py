import types
import unittest

# core/pdf_ocr.py imports google.genai lazily (inside OCRProcessor.__init__),
# so the module and every method that doesn't touch self._client can be
# tested without the real google-genai package installed or any network
# access -- same pattern as tests/test_grading_rubric.py uses for
# core/grading.GradingEngine.
from core.pdf_ocr import OCRProcessor


def _processor():
    """Build an OCRProcessor without calling __init__ (which requires the
    google-genai package to construct a live model client)."""
    return object.__new__(OCRProcessor)


def _fake_client(responses):
    """A stand-in for genai.Client() exposing just .models.generate_content().

    `responses` is a list; each call to generate_content() pops the next
    response off the front (initial-extraction call first, then the
    refinement call), so tests can control what each of the two OCR passes
    "returns" independently.
    """
    remaining = list(responses)

    def generate_content(model, contents):
        return remaining.pop(0)

    return types.SimpleNamespace(models=types.SimpleNamespace(generate_content=generate_content))


def _response(text):
    return types.SimpleNamespace(text=text)


class OCRCommentaryPreventionTests(unittest.TestCase):
    """Change 2: the OCR output must contain only the student's handwritten
    transcription, never Gemini's commentary about the transcription."""

    def setUp(self):
        self.processor = _processor()
        self.image = object()  # PIL.Image is never actually touched by the fake client

    def test_final_output_does_not_contain_here_is_the_transcript_style_commentary(self):
        self.processor._client = _fake_client([
            _response("Mitochondria is the powerhouse of the cell."),
            _response(
                "Based on a careful review of the handwritten image, the candidate transcript is extremely "
                "accurate.\nHere is the refined transcript:\nMitochondria is the powerhouse of the cell."
            ),
        ])
        result = self.processor._process_single_image(self.image)
        lowered = result.lower()
        self.assertNotIn("based on a careful review", lowered)
        self.assertNotIn("here is the refined transcript", lowered)
        self.assertNotIn("candidate transcript", lowered)

    def test_final_output_strips_a_wrapping_code_fence_if_the_model_adds_one(self):
        self.processor._client = _fake_client([
            _response("Question 1 answer text"),
            _response("```\nQuestion 1 answer text\n```"),
        ])
        result = self.processor._process_single_image(self.image)
        self.assertNotIn("```", result)
        self.assertEqual(result, "Question 1 answer text")

    def test_prompts_explicitly_instruct_no_commentary_or_labels(self):
        # Assert on the actual prompt text sent to Gemini, not just the
        # (mocked) response, so this test would fail if the anti-commentary
        # instructions were ever accidentally removed from the prompts.
        captured = {}

        def generate_content(model, contents):
            call = "initial" if "initial" not in captured else "refine"
            captured[call] = contents[1]
            return _response("student answer text")

        self.processor._client = types.SimpleNamespace(
            models=types.SimpleNamespace(generate_content=generate_content)
        )
        self.processor._process_single_image(self.image)

        for prompt_text in captured.values():
            self.assertIn("ONLY", prompt_text)
            self.assertIn("Do not provide analysis", prompt_text)
            self.assertIn("Do not add Markdown", prompt_text)
            self.assertIn("Do not describe the image", prompt_text)
            self.assertIn("Here is the", prompt_text)  # forbidden-phrase example is named explicitly


class OCRContentFidelityTests(unittest.TestCase):
    """The prompt strengthening must not come at the cost of altering the
    student's actual words, spelling, or notation."""

    def setUp(self):
        self.processor = _processor()
        self.image = object()

    def test_genuine_student_spelling_mistakes_survive_both_passes_unchanged(self):
        misspelled = "The tyre presure becomees mone when it gets hot."
        self.processor._client = _fake_client([
            _response(misspelled),
            _response(misspelled),
        ])
        result = self.processor._process_single_image(self.image)
        self.assertIn("presure", result)
        self.assertIn("becomees", result)
        self.assertIn("mone", result)

    def test_scientific_notation_and_symbols_are_preserved(self):
        text_with_symbols = "The chlorine forms Cl\u2082 gas; \u2202y/\u2202x and \u03bb are also present."
        self.processor._client = _fake_client([
            _response(text_with_symbols),
            _response(text_with_symbols),
        ])
        result = self.processor._process_single_image(self.image)
        self.assertIn("Cl\u2082", result)
        self.assertIn("\u2202y/\u2202x", result)
        self.assertIn("\u03bb", result)

    def test_line_ordering_is_preserved_through_both_passes(self):
        multiline = "Line one about oxidation.\nLine two about reduction.\nLine three, the conclusion."
        self.processor._client = _fake_client([
            _response(multiline),
            _response(multiline),
        ])
        result = self.processor._process_single_image(self.image)
        self.assertEqual(result.splitlines(), multiline.splitlines())


class RefinementPassUsesInitialTranscriptTests(unittest.TestCase):
    """Confirms (rather than assumes) that the second OCR call is a genuine
    refinement of the first: the initial transcript text must actually be
    embedded in the prompt sent for the second call."""

    def test_second_call_prompt_contains_the_first_calls_output(self):
        processor = _processor()
        initial_text = "Osmosis moves water across a semi-permeable membrane."
        captured_second_call_prompt = {}

        call_count = {"n": 0}

        def generate_content(model, contents):
            call_count["n"] += 1
            if call_count["n"] == 1:
                return _response(initial_text)
            captured_second_call_prompt["text"] = contents[1]
            return _response(initial_text)

        processor._client = types.SimpleNamespace(
            models=types.SimpleNamespace(generate_content=generate_content)
        )
        processor._process_single_image(object())

        self.assertEqual(call_count["n"], 2)
        self.assertIn(initial_text, captured_second_call_prompt["text"])


class OCRErrorHandlingTests(unittest.TestCase):
    def test_empty_initial_response_raises_ocr_processing_error(self):
        from core.pdf_ocr import OCRProcessingError

        processor = _processor()
        processor._client = _fake_client([_response("")])
        with self.assertRaises(OCRProcessingError):
            processor._process_single_image(object())

    def test_empty_refinement_response_raises_ocr_processing_error(self):
        from core.pdf_ocr import OCRProcessingError

        processor = _processor()
        processor._client = _fake_client([_response("some text"), _response("   ")])
        with self.assertRaises(OCRProcessingError):
            processor._process_single_image(object())


if __name__ == "__main__":
    unittest.main()
