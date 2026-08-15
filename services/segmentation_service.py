import re

from domain.models import AnswerSegment, OcrDocument


QUESTION_LABEL = re.compile(r"^\s*(?:question|q|answer)\s*(\d{1,3})(?:\s*[.:)\-]|\s*$)", re.IGNORECASE)
NUMBERED_LABEL = re.compile(r"^\s*(\d{1,3})[.)]\s+")

# Detection-confidence assigned to a regex-matched question label. This is a
# statement about how sure the *segmenter* is that the line is a genuine
# question boundary given a deterministic pattern match — not an OCR
# confidence score. The current OCR integration (core/pdf_ocr.py) does not
# provide real per-line geometry or confidence, so segmentation is explicitly
# regex/text based here: a label either matches one of the allowed question
# numbers or it doesn't, with no fabricated layout signal used to grade that
# match up or down.
REGEX_MATCH_CONFIDENCE = 1.0


class SegmentationService:
    """Question-aware segmentation: regex/text matching, then constrained LLM fallback.

    Pipeline: Question Detection -> Regex -> LLM fallback -> Answer Segments.
    There is no layout-detection step: the current OCR source does not supply
    real bounding boxes, so a fabricated left-margin heuristic is not used.
    """

    def segment(self, document: OcrDocument, question_numbers: list[str], fallback) -> list[AnswerSegment]:
        lines = [(page.page_number, line) for page in document.pages for line in page.lines]
        starts = self._detect_starts(lines, set(question_numbers))
        if not starts:
            starts = self._llm_starts(document.text, question_numbers, fallback, lines)
        if not starts:
            return [AnswerSegment(None, document.text, tuple(page.page_number for page in document.pages), 0.0, "unresolved")]
        return self._build_segments(lines, starts)

    def _detect_starts(self, lines, allowed: set[str]):
        starts = []
        for index, (_, line) in enumerate(lines):
            match = QUESTION_LABEL.match(line.text) or NUMBERED_LABEL.match(line.text)
            if not match or match.group(1) not in allowed:
                continue
            starts.append((index, match.group(1), REGEX_MATCH_CONFIDENCE, "regex"))
        return starts

    def _llm_starts(self, text, question_numbers, fallback, lines):
        inferred = fallback.segment_fallback(text, question_numbers)
        starts = []
        for item in inferred:
            question = str(item.get("question_number", ""))
            anchor = str(item.get("starts_with", "")).strip().lower()
            if question not in question_numbers or not anchor:
                continue
            for index, (_, line) in enumerate(lines):
                if line.text.strip().lower().startswith(anchor):
                    starts.append((index, question, float(item.get("confidence", 0.5)), "llm_fallback"))
                    break
        return sorted({(index, question, confidence, method) for index, question, confidence, method in starts})

    def _build_segments(self, lines, starts):
        segments = []
        for position, (start, question, confidence, method) in enumerate(starts):
            end = starts[position + 1][0] if position + 1 < len(starts) else len(lines)
            selected = lines[start + 1:end]
            text = "\n".join(line.text for _, line in selected).strip()
            pages = tuple(sorted({page for page, _ in selected}))
            segments.append(AnswerSegment(question, text, pages, confidence, method))
        return segments
