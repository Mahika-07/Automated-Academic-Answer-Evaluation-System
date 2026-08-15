"""The only place where concrete provider implementations are wired together."""

from adapters.faiss_retriever import FaissRetriever
from adapters.gemini_grader import GeminiGrader
from adapters.gemini_ocr import GeminiOCR
from adapters.pdf_reference_importer import PdfReferenceImporter
from config.settings import configure_environment
from services.evaluation_service import EvaluationService
from storage.file_repository import FileRepository


def create_evaluation_service(api_key: str) -> EvaluationService:
    configure_environment()
    return EvaluationService(
        ocr=GeminiOCR(api_key),
        grader=GeminiGrader(api_key),
        retriever=FaissRetriever(),
        storage=FileRepository(),
        reference_importer=PdfReferenceImporter(api_key),
    )
