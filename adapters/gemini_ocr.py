from core.pdf_ocr import OCRProcessor
from domain.models import OcrDocument


class GeminiOCR:
    """OCR port implemented by the existing Gemini OCR provider."""

    def __init__(self, api_key: str):
        self._processor = OCRProcessor(api_key=api_key)

    @property
    def model_version(self) -> str:
        return self._processor.MODEL_VERSION

    def extract_text_from_file(self, file_path: str) -> str:
        return self._processor.extract_text_from_file(file_path)

    def extract_document(self, file_path: str) -> OcrDocument:
        return self._processor.extract_document(file_path)

    def segment_fallback(self, text: str, question_numbers: list[str]) -> list[dict]:
        return self._processor.segment_answers(text, question_numbers)
