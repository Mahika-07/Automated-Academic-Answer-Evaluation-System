from pathlib import Path

from core.ref_converter import convert_pdf_to_reference_json


class PdfReferenceImporter:
    """Imports the existing PDF marking-scheme format into the JSON repository format."""

    def __init__(self, api_key: str):
        self._api_key = api_key

    def convert_pdf(self, pdf_path: str) -> str:
        return convert_pdf_to_reference_json(pdf_path, str(Path(pdf_path).with_suffix(".json")), self._api_key)
