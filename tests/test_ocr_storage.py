import json
import shutil
import tempfile
import unittest
from pathlib import Path

from domain.models import OcrDocument, OcrLine, OcrPage
from storage.file_repository import FileRepository


class OcrJsonStorageTests(unittest.TestCase):
    def setUp(self):
        self.workdir = Path(tempfile.mkdtemp())
        self.repository = FileRepository()
        self.source = self.workdir / "Answer1.jpeg"
        self.source.write_bytes(b"fake-image-bytes")
        self.document = OcrDocument(
            text="Question 1\nMitochondria is the powerhouse of the cell.",
            pages=(
                OcrPage(1, (
                    OcrLine("Question 1"),
                    OcrLine("Mitochondria is the powerhouse of the cell."),
                )),
            ),
            created_at="2026-08-11T09:00:00+00:00",
            model_version="gemini-3.5-flash",
        )

    def tearDown(self):
        shutil.rmtree(self.workdir, ignore_errors=True)
        # save_ocr_document() writes under the repo-relative ".cache/ocr" directory
        # by design (see FileRepository._ocr_cache_path); clean up what tests wrote.
        shutil.rmtree(Path(".cache") / "ocr", ignore_errors=True)

    def test_save_ocr_artifact_writes_json_not_pdf(self):
        output = self.repository.save_ocr_artifact(self.workdir / "Answer1_ocr.json", self.document)
        self.assertEqual(output.suffix, ".json")
        self.assertFalse((self.workdir / "Answer1_ocr.pdf").exists())
        payload = json.loads(output.read_text(encoding="utf-8"))
        self.assertEqual(payload["model_version"], "gemini-3.5-flash")
        self.assertEqual(payload["created_at"], "2026-08-11T09:00:00+00:00")

    def test_stored_json_preserves_text_and_page_numbers(self):
        output = self.repository.save_ocr_artifact(self.workdir / "Answer1_ocr.json", self.document)
        payload = json.loads(output.read_text(encoding="utf-8"))
        page = payload["pages"][0]
        self.assertEqual(page["page_number"], 1)
        first_line = page["lines"][0]
        self.assertEqual(first_line["text"], "Question 1")

    def test_ocr_json_no_longer_contains_bounding_box_or_confidence_fields(self):
        # Change 1: these fields were unused/misleading placeholders (always
        # null, since the current Gemini OCR integration never produces real
        # per-line geometry or a calibrated confidence score) and have been
        # removed from the schema entirely, not just left as null.
        output = self.repository.save_ocr_artifact(self.workdir / "Answer1_ocr.json", self.document)
        payload = json.loads(output.read_text(encoding="utf-8"))
        first_line = payload["pages"][0]["lines"][0]
        self.assertNotIn("bounding_box", first_line)
        self.assertNotIn("confidence", first_line)
        self.assertEqual(set(first_line), {"text"})

    def test_ocr_cache_round_trip_reconstructs_identical_document(self):
        self.repository.save_ocr_document(self.source, self.document)
        cached = self.repository.load_ocr_document(self.source, "gemini-3.5-flash")
        self.assertIsNotNone(cached)
        self.assertEqual(cached.text, self.document.text)
        self.assertEqual(cached.model_version, self.document.model_version)
        self.assertEqual(cached.pages[0].lines[0].text, self.document.pages[0].lines[0].text)

    def test_cache_is_scoped_to_both_file_content_and_model_version(self):
        self.repository.save_ocr_document(self.source, self.document)
        # Same file, different model version -> cache miss (avoids serving stale OCR
        # after a model upgrade).
        self.assertIsNone(self.repository.load_ocr_document(self.source, "some-other-model"))

    def test_cache_miss_when_source_file_content_changes(self):
        self.repository.save_ocr_document(self.source, self.document)
        self.source.write_bytes(b"different-image-bytes")
        self.assertIsNone(self.repository.load_ocr_document(self.source, "gemini-3.5-flash"))

    def test_corrupted_cache_file_is_treated_as_a_miss_not_a_crash(self):
        cache_path = self.repository._ocr_cache_path(self.source, "gemini-3.5-flash")
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text("{not valid json", encoding="utf-8")
        self.assertIsNone(self.repository.load_ocr_document(self.source, "gemini-3.5-flash"))

    def test_old_cache_entries_with_now_removed_fields_still_load(self):
        # Backward compatibility: cache files written before Change 1 still
        # have "bounding_box"/"confidence" keys on disk. Loading must ignore
        # them gracefully rather than crash, since OcrLine no longer accepts
        # those keys as constructor arguments.
        cache_path = self.repository._ocr_cache_path(self.source, "gemini-3.5-flash")
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        legacy_payload = {
            "text": "Question 1",
            "created_at": "2026-08-11T09:00:00+00:00",
            "model_version": "gemini-3.5-flash",
            "pages": [{"page_number": 1, "lines": [
                {"text": "Question 1", "bounding_box": [0.05, 0.0, 0.3, 0.02], "confidence": 0.95}
            ]}],
        }
        cache_path.write_text(json.dumps(legacy_payload), encoding="utf-8")
        cached = self.repository.load_ocr_document(self.source, "gemini-3.5-flash")
        self.assertIsNotNone(cached)
        self.assertEqual(cached.pages[0].lines[0].text, "Question 1")


if __name__ == "__main__":
    unittest.main()
