import json
import hashlib
from pathlib import Path

from domain.models import OcrDocument, OcrLine, OcrPage


class FileRepository:
    """Filesystem implementation for the application's current JSON/TXT artifacts."""

    SUPPORTED_INPUTS = {".pdf", ".txt", ".json", ".jpg", ".jpeg", ".png", ".webp"}

    def load_references(self, reference_file: str) -> dict[str, str]:
        try:
            with Path(reference_file).open("r", encoding="utf-8") as file:
                references = json.load(file)
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"Unable to load reference answers from {reference_file}") from exc
        if not isinstance(references, dict) or not references:
            raise ValueError("Reference answer JSON must be a non-empty object")
        return references

    def list_submission_files(self, directory: str) -> list[Path]:
        root = Path(directory)
        return sorted(path for path in root.iterdir() if path.is_file() and path.suffix.lower() in self.SUPPORTED_INPUTS)

    def read_text(self, path: Path) -> str:
        if path.suffix.lower() == ".json":
            payload = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(payload, dict) and isinstance(payload.get("text"), str):
                return payload["text"]
            raise ValueError(f"OCR JSON file does not contain text: {path}")
        return path.read_text(encoding="utf-8")

    def save_text(self, path: Path, text: str) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return path

    def save_evaluation(self, path: Path, payload: dict) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        return path

    def load_ocr_document(self, source: Path, model_version: str) -> OcrDocument | None:
        cache_path = self._ocr_cache_path(source, model_version)
        if not cache_path.exists():
            return None
        try:
            payload = json.loads(cache_path.read_text(encoding="utf-8"))
            pages = tuple(OcrPage(page["page_number"], tuple(
                OcrLine(line["text"]) for line in page["lines"]
            )) for page in payload["pages"])
            return OcrDocument(payload["text"], pages, payload["created_at"], payload["model_version"])
        except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
            return None

    def save_ocr_document(self, source: Path, document: OcrDocument) -> Path:
        cache_path = self._ocr_cache_path(source, document.model_version)
        return self._write_ocr_document(cache_path, document)

    def save_ocr_artifact(self, path: Path, document: OcrDocument) -> Path:
        return self._write_ocr_document(path, document)

    @staticmethod
    def _write_ocr_document(cache_path: Path, document: OcrDocument) -> Path:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "text": document.text, "created_at": document.created_at, "model_version": document.model_version,
            "pages": [{"page_number": page.page_number, "lines": [
                {"text": line.text} for line in page.lines
            ]} for page in document.pages],
        }
        cache_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return cache_path

    @staticmethod
    def _ocr_cache_path(source: Path, model_version: str) -> Path:
        content_hash = hashlib.sha256(source.read_bytes()).hexdigest()
        version_hash = hashlib.sha256(model_version.encode("utf-8")).hexdigest()[:12]
        return Path(".cache") / "ocr" / f"{content_hash}_{version_hash}.json"
