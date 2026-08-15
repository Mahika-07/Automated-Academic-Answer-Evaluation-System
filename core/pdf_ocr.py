import os
import logging
import json
import re
from datetime import datetime, timezone
from pdf2image import convert_from_path
from PIL import Image

logger = logging.getLogger(__name__)


class OCRProcessingError(RuntimeError):
    """Raised when an uploaded document cannot be converted to OCR text."""

class OCRProcessor:
    MODEL_VERSION = "gemini-3.5-flash"
    def __init__(self, api_key=None):
        # Imported lazily so this module (and its pure-Python helpers, e.g. the
        # page/line parser in extract_document) can be imported and unit-tested
        # without the google-genai package installed.
        from google import genai

        # Client() picks up GEMINI_API_KEY/GOOGLE_API_KEY from the environment
        # when no key is passed explicitly; never logged or written to disk.
        self._client = genai.Client(api_key=api_key) if api_key else genai.Client()

    def extract_document(self, file_path):
        """Return the canonical OCR artifact: transcript text grouped into pages/lines.

        The current Gemini OCR integration only returns transcript text — it does
        not provide real per-line bounding boxes or a calibrated confidence score,
        so OcrLine carries only the fields Gemini actually produces (see
        domain/models.py); we do not fabricate geometry or confidence.
        """
        from domain.models import OcrDocument, OcrLine, OcrPage

        text = self.extract_text_from_file(file_path)
        pages = []
        page_number = 1
        page_lines = []
        for raw_line in text.splitlines():
            page_match = re.match(r"^--- Page (\d+) ---$", raw_line.strip())
            if page_match:
                if page_lines:
                    pages.append(OcrPage(page_number, tuple(page_lines)))
                page_number = int(page_match.group(1))
                page_lines = []
                continue
            if raw_line.strip():
                page_lines.append(OcrLine(raw_line))
        if page_lines or not pages:
            pages.append(OcrPage(page_number, tuple(page_lines)))
        return OcrDocument(text, tuple(pages), datetime.now(timezone.utc).isoformat(), self.MODEL_VERSION)

    def segment_answers(self, text, question_numbers):
        """Constrained fallback used only when regex/layout cannot find question labels."""
        prompt = f"""Identify answer boundaries in the supplied OCR transcript. Known question numbers: {question_numbers}.
Return JSON only: {{"segments":[{{"question_number":"1","starts_with":"exact first line","confidence":0.0}}]}}.
Do not invent question numbers and do not rewrite the transcript.
Transcript:\n{text}"""
        try:
            response = self._client.models.generate_content(model=self.MODEL_VERSION, contents=prompt)
            raw = getattr(response, "text", "").strip()
            raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.IGNORECASE)
            payload = json.loads(raw)
            segments = payload.get("segments", [])
            return segments if isinstance(segments, list) else []
        except (ValueError, TypeError, RuntimeError):
            logger.warning("LLM segmentation fallback failed", exc_info=True)
            return []
    
    def extract_text_from_file(self, file_path):
        """Extract text from a file (PDF or image)"""
        file_ext = os.path.splitext(file_path)[1].lower()
        
        # For image files, process directly
        if file_ext in ['.jpg', '.jpeg', '.png', '.webp']:
            logger.info("Processing image: %s", os.path.basename(file_path))
            try:
                img = Image.open(file_path)
                return self._process_single_image(img)
            except (OSError, ValueError) as exc:
                raise OCRProcessingError(f"Unable to process image {file_path}") from exc
                
        # For PDFs, try to convert to images first
        elif file_ext == '.pdf':
            logger.info("Processing PDF: %s", os.path.basename(file_path))
            try:
                images = convert_from_path(file_path)
                if not images:
                    raise OCRProcessingError(f"PDF contains no pages: {file_path}")
                pages = []
                
                for i, img in enumerate(images):
                    logger.info("Processing page %d/%d", i + 1, len(images))
                    page_text = self._process_single_image(img)
                    pages.append(f"--- Page {i + 1} ---\n\n{page_text}")
                    
                return "\n\n".join(pages)
            except OCRProcessingError:
                raise
            except (OSError, ValueError, RuntimeError) as exc:
                # If PDF processing fails, try to open it as an image
                # (sometimes image files are mistakenly saved with .pdf extension)
                try:
                    logger.warning("PDF conversion failed; trying image fallback", exc_info=True)
                    img = Image.open(file_path)
                    return self._process_single_image(img)
                except (OSError, ValueError) as image_exc:
                    raise OCRProcessingError(f"Unable to process PDF {file_path}") from image_exc
        else:
            raise OCRProcessingError(f"Unsupported file format: {file_ext}")

    def _process_single_image(self, img):
        """Process a single image and extract text"""
        # Initial extraction
        prompt_initial = [
            img,
            """You are an expert in extracting handwritten text from scanned student answer scripts. 
    Your task is to accurately extract the handwritten content while ensuring fidelity to the original writing style and structure. 
    Follow these strict guidelines:

    1. **Accurate Extraction:** Extract the handwritten text exactly as it appears, preserving original spacing, punctuation, and line breaks.

    2. **Handling Scratched-Out Text:** 
    - If a word or phrase is visibly scratched out (e.g., crossed out using lines or scribbles):  
    - Either omit it entirely from the extracted text **OR**  
    - Retain it but apply strikethrough formatting using `~~word~~` (Markdown format). 
    - Do not attempt to guess or reconstruct scratched-out words.

    Excluding Diagrams, Graphs, Tables, and Equations:
    - **Diagrams & Flowcharts:** Detect and exclude them, replacing them with '[Diagram Detected: This section contains a diagram or flowchart illustrating a concept or process.]'.
    - **Graphs:** Replace with '[Graph Detected: This section contains a visual representation of data, such as trends, distributions, or comparisons.]'.
    - **Tables:** Insert '[Table Detected: A structured table with numerical or categorical data is present.]'
    - **Equations:** Replace with '[Equation Detected: A mathematical formula or expression is present.]'

    4. **Preserving Annotations:**  
    - If additional notes, comments, or margin annotations are present, extract them separately and label them as **"Annotations"**.

    5. **No Grammar or Content Correction:**  
    - Do not modify spelling mistakes, grammar, or factual content. Extract the text exactly as written, correcting only **recognition errors**.
    - Preserve the student's original spelling, grammar, punctuation and wording, including genuine mistakes (for example a misspelling like "becomees", "mone", or "presure" must be transcribed exactly as written, not silently corrected).
    - Preserve scientific notation, equations, symbols and numbers exactly as written (e.g. subscripts such as Cl2, Greek letters, exponents).

    6. **Ensure High Accuracy:**  
    - Cross-check extracted text to prevent common OCR errors, such as misreading '1' as 'l' or 'O' as '0'.

    7. **Output Contains Only the Transcription:**
    - Return ONLY the student's handwritten content, exactly as it appears on the page.
    - Do not provide analysis, summaries, or explanations of what you did.
    - Do not add an introduction or conclusion.
    - Do not say things like "Here is the transcript", "Based on a careful review", or otherwise describe the transcription process or your confidence in it.
    - Do not add Markdown formatting, headings, or code fences around the whole response.
    - Do not add labels such as "Transcript:" or "Candidate transcript:".
    - Do not describe the image itself (e.g. do not say what the page looks like).
    - The entire response must consist only of the student's transcription (plus the bracketed diagram/graph/table/equation placeholders and the "Annotations" label described above, when applicable) -- nothing else."""
        ]
        response_initial = self._client.models.generate_content(model=self.MODEL_VERSION, contents=prompt_initial)
        initial_text = getattr(response_initial, "text", "").strip()
        if not initial_text:
            raise OCRProcessingError("Initial OCR response did not contain text")
        
        # Refinement pass
        prompt_refine = [
            img,
            f"""You are an expert in handwritten text recognition and refinement. You are reviewing a candidate transcript, not performing OCR from scratch.

    Candidate transcript:
    <candidate_transcript>
    {initial_text}
    </candidate_transcript>

    Your task is to compare only this candidate transcript against the handwritten content in the provided image. Preserve every candidate line that is already correct; make the smallest possible corrections for visible OCR recognition errors.

    **Guidelines:**
    1. **Exact Character Matching:** Ensure accuracy of characters including symbols like ∫, λ, π, Σ, ∂, subscripts/superscripts (e.g. Cl2), and numbers.
    2. **Scratched Text:** Use ~~strike~~ format or omit.
    3. **Diagrams/Graphs/Tables/Equations:** Replace with appropriate placeholder text (as defined in initial prompt).
    4. **Preserve Formatting & Spacing:** Line breaks, spaces, punctuations must be intact.
    5. **Only Fix Recognition Errors:** No grammar/spelling corrections, no added explanation, and do not invent text that cannot be read. Preserve the student's original spelling, grammar, punctuation and wording -- including genuine mistakes such as "becomees", "mone", or "presure" -- exactly as they appear; only fix a word if the candidate transcript clearly misread the handwriting.
    6. **Final Validation:** Double-check output matches handwriting.

    **Output Format -- Transcription Only:**
    - Return ONLY the student's handwritten content, exactly as it should read after your corrections.
    - Do not provide analysis, summaries, or explanations of what you changed.
    - Do not add an introduction or conclusion.
    - Do not say things like "Here is the refined transcript", "Based on a careful review", or otherwise comment on OCR accuracy or the review process.
    - Do not add Markdown formatting, headings, or code fences around the whole response.
    - Do not add labels such as "Transcript:" or "Refined transcript:".
    - Do not describe the image itself.
    - The entire response must consist only of the student's transcription (plus the bracketed diagram/graph/table/equation placeholders and the "Annotations" label described above, when applicable) -- nothing else."""
        ]
        response_refine = self._client.models.generate_content(model=self.MODEL_VERSION, contents=prompt_refine)
        refined_text = getattr(response_refine, "text", "").strip()
        if not refined_text:
            raise OCRProcessingError("OCR verification response did not contain text")
        return self._strip_incidental_formatting(refined_text)

    @staticmethod
    def _strip_incidental_formatting(text):
        """Defensive backstop only -- the primary fix is the prompt itself
        (see prompt_initial/prompt_refine above), which now explicitly
        forbids commentary, labels, and code fences. This method exists only
        in case the model still adds one of those *despite* being told not
        to, and does two narrowly-scoped things:

        1. Strips a wrapping ``` code fence ``` if present.
        2. Strips a small, explicit set of known Gemini self-referential
           preamble lines (e.g. "Based on a careful review of the
           handwritten image..." / "Here is the refined transcript:") --
           but ONLY from the very start of the response, and ONLY while
           each line at the start matches one of these known patterns. It
           never touches the middle or end of the text, so it cannot alter
           genuine student content; if a line at the start doesn't match a
           known commentary pattern, stripping stops immediately.
        """
        cleaned = re.sub(r"^```(?:[A-Za-z]*)?\s*\n?|\n?\s*```$", "", text.strip())

        commentary_line_patterns = (
            r"^\s*based on (a |my )?(careful|thorough|close)\s+review of the (handwritten )?image.*$",
            r"^\s*here(?:'s| is) the (refined|final|corrected|updated|candidate)?\s*transcript:?\s*$",
            r"^\s*(the )?candidate transcript is (extremely |very |highly )?accurate.*$",
            r"^\s*i(?:'ve| have) (carefully |thoroughly |closely )?(reviewed|extracted|transcribed|compared).*$",
            r"^\s*(this is|below is) (the |my )?(refined|final|corrected)?\s*transcript.*$",
        )
        lines = cleaned.splitlines()
        start = 0
        while start < len(lines) and any(
            re.match(pattern, lines[start], flags=re.IGNORECASE) for pattern in commentary_line_patterns
        ):
            start += 1
        if start:
            cleaned = "\n".join(lines[start:]).lstrip("\n")
        return cleaned


def main():
    """Compatibility entry point delegated to the application service CLI."""
    import sys
    from cli.main import _run_ocr

    _run_ocr(sys.argv[1:])


if __name__ == "__main__":
    from core.logging_config import configure_logging
    configure_logging()
    main()
