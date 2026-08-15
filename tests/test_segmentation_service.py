import unittest

from domain.models import OcrDocument, OcrLine, OcrPage
from services.segmentation_service import REGEX_MATCH_CONFIDENCE, SegmentationService


def _line(text):
    # OcrLine no longer carries bounding_box/confidence at all (see Change 1):
    # the current OCR integration does not provide real per-line geometry or
    # confidence (see core/pdf_ocr.py), so those fields were removed rather
    # than kept as always-None placeholders.
    return OcrLine(text)


def _document(*page_lines):
    pages = tuple(OcrPage(index + 1, tuple(lines)) for index, lines in enumerate(page_lines))
    text = "\n".join(line.text for lines in page_lines for line in lines)
    return OcrDocument(text, pages, "2026-01-01T00:00:00Z", "test-model")


class _NoOpFallback:
    """Fallback stub that should never be reached when regex detection succeeds."""

    def segment_fallback(self, text, question_numbers):
        raise AssertionError("LLM fallback should not be used when regex detection succeeds")


class _StubLLMFallback:
    def __init__(self, segments):
        self._segments = segments

    def segment_fallback(self, text, question_numbers):
        return self._segments


class SegmentationServiceTests(unittest.TestCase):
    def setUp(self):
        self.service = SegmentationService()

    def test_regex_detects_question_labels_regardless_of_ocr_geometry(self):
        # No bounding_box/confidence fields exist on OcrLine at all any more,
        # confirming detection is purely text/regex based, not layout based.
        document = _document([
            _line("Question 1"),
            _line("The mitochondria is the powerhouse of the cell."),
            _line("Question 2"),
            _line("Osmosis moves water across a membrane."),
        ])
        segments = self.service.segment(document, ["1", "2"], _NoOpFallback())

        self.assertEqual([segment.question_number for segment in segments], ["1", "2"])
        self.assertEqual(segments[0].text, "The mitochondria is the powerhouse of the cell.")
        self.assertEqual(segments[1].text, "Osmosis moves water across a membrane.")
        self.assertEqual(segments[0].method, "regex")

    def test_numbered_label_without_question_word_is_detected(self):
        document = _document([
            _line("1. Explain diffusion."),
            _line("Diffusion is the net movement of particles."),
        ])
        segments = self.service.segment(document, ["1"], _NoOpFallback())
        self.assertEqual(segments[0].question_number, "1")
        self.assertEqual(segments[0].text, "Diffusion is the net movement of particles.")

    def test_unknown_question_numbers_are_ignored_by_regex_detection(self):
        # "Question 9" isn't in the expected set, so it must not be treated as a label.
        document = _document([
            _line("Question 9"),
            _line("Some stray text that looks like a label but isn't expected."),
        ])
        segments = self.service.segment(document, ["1"], _StubLLMFallback([]))
        self.assertEqual(len(segments), 1)
        self.assertEqual(segments[0].method, "unresolved")

    def test_regex_matches_do_not_use_a_fabricated_layout_signal(self):
        # Every regex-matched label gets the same fixed detection confidence,
        # whether or not it happens to be indented in the OCR transcript --
        # there is no real bounding-box data to weight it by, and none is
        # fabricated to imply otherwise.
        document = _document([
            _line("Question 1"),
            _line("    indented continuation"),
            _line("    Question 2"),  # indented in the raw text, still a valid label
            _line("answer text"),
        ])
        segments = self.service.segment(document, ["1", "2"], _NoOpFallback())
        for segment in segments:
            self.assertEqual(segment.method, "regex")
            self.assertEqual(segment.confidence, REGEX_MATCH_CONFIDENCE)

    def test_llm_fallback_is_used_only_when_regex_finds_nothing(self):
        document = _document([
            _line("no machine readable labels at all"),
            _line("just free-flowing handwriting text"),
        ])
        fallback = _StubLLMFallback([
            {"question_number": "1", "starts_with": "no machine readable labels at all", "confidence": 0.6},
        ])
        segments = self.service.segment(document, ["1"], fallback)
        self.assertEqual(segments[0].question_number, "1")
        self.assertEqual(segments[0].method, "llm_fallback")
        self.assertAlmostEqual(segments[0].confidence, 0.6)

    def test_llm_fallback_cannot_invent_out_of_scope_question_numbers(self):
        document = _document([_line("ambiguous text")])
        fallback = _StubLLMFallback([
            {"question_number": "99", "starts_with": "ambiguous text", "confidence": 0.9},
        ])
        segments = self.service.segment(document, ["1"], fallback)
        self.assertEqual(len(segments), 1)
        self.assertEqual(segments[0].method, "unresolved")

    def test_completely_unresolvable_document_falls_back_to_single_unresolved_segment(self):
        document = _document([_line("totally unlabeled content")])
        segments = self.service.segment(document, ["1"], _StubLLMFallback([]))
        self.assertEqual(len(segments), 1)
        self.assertIsNone(segments[0].question_number)
        self.assertEqual(segments[0].method, "unresolved")
        self.assertEqual(segments[0].confidence, 0.0)


if __name__ == "__main__":
    unittest.main()
