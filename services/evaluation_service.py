import logging
from pathlib import Path

from domain.models import EvaluationResult, MatchResult, StoredResult
from domain.ports import LLMGrader, OCR, ReferenceImporter, Retriever, Storage
from services.segmentation_service import SegmentationService

logger = logging.getLogger(__name__)


class EvaluationService:
    """Coordinates evaluation use cases without knowing providers, UI, or CLI details."""

    def __init__(self, ocr: OCR, grader: LLMGrader, retriever: Retriever, storage: Storage, reference_importer: ReferenceImporter | None = None):
        self._ocr = ocr
        self._grader = grader
        self._retriever = retriever
        self._storage = storage
        self._reference_importer = reference_importer
        self._segmenter = SegmentationService()

    def extract_text(self, file_path: str) -> str:
        return self._ocr.extract_text_from_file(file_path)

    def extract_document(self, file_path: str):
        source = Path(file_path)
        model_version = getattr(self._ocr, "model_version", "unknown")
        cached = self._storage.load_ocr_document(source, model_version)
        if cached is not None:
            logger.info("Using cached OCR artifact for %s", source.name)
            return cached
        document = self._ocr.extract_document(file_path)
        self._storage.save_ocr_document(source, document)
        return document

    def grade_answer(self, student_answer: str, reference_answer: str, question_text: str = "") -> dict:
        """The single grading implementation shared by every delivery mechanism."""
        return self._grader.grade_answer(student_answer, reference_answer, question_text=question_text)

    def load_references(self, reference_file: str) -> dict[str, str]:
        if reference_file.lower().endswith(".pdf"):
            if self._reference_importer is None:
                raise ValueError("PDF reference import is not configured")
            reference_file = self._reference_importer.convert_pdf(reference_file)
        return self._storage.load_references(reference_file)

    def extract_directory(self, input_dir: str, output_dir: str) -> list[Path]:
        """Extract all supported inputs and persist the existing TXT OCR artifact format."""
        outputs: list[Path] = []
        for source in self._storage.list_submission_files(input_dir):
            if source.suffix.lower() == ".txt":
                continue
            document = self.extract_document(str(source))
            output = self._storage.save_ocr_artifact(Path(output_dir) / f"{source.stem}_ocr.json", document)
            outputs.append(output)
            logger.info("Saved OCR text for %s", source.name)
        return outputs

    def match_reference(self, student_answer: str, references: dict[str, str]) -> MatchResult:
        self._prepare_retriever(references)
        questions = list(references)
        # Ask the existing retriever for the top-2 candidates (when there are
        # at least two reference questions) rather than just the winner. This
        # does not change retrieval itself (same BM25 -> dense -> RRF ->
        # cross-encoder pipeline, same final ranking) -- it only lets us see
        # the runner-up's score so _accept_retrieval_match has real top-1 vs
        # top-2 separation evidence to reason about, instead of the raw top-1
        # score alone.
        top_k = min(2, len(questions)) if questions else 1
        matches = self._retriever.search(student_answer, top_k=top_k)
        if not matches:
            return MatchResult(None, 0.0)
        best = matches[0]
        result = MatchResult(
            questions[best["index"]], float(best["score"]),
            signals_agree=bool(best.get("signals_agree", False)),
        )
        if len(matches) > 1:
            runner_up = matches[1]
            result = MatchResult(
                questions[best["index"]], float(best["score"]),
                runner_up_question=questions[runner_up["index"]], runner_up_score=float(runner_up["score"]),
                signals_agree=bool(best.get("signals_agree", False)),
            )
        return result

    def grade_directory(self, input_dir: str, output_dir: str, references: dict[str, str], force_match: bool = False, assignments: list[list[str]] | None = None) -> list[StoredResult]:
        assignment_map = {name: int(question_index) - 1 for name, question_index in assignments or []}
        questions = list(references)
        self._prepare_retriever(references)
        stored_results: list[StoredResult] = []
        for source in self._storage.list_submission_files(input_dir):
            try:
                student_answer = self._read_submission(source)
                match = self.match_reference(student_answer, references)
                question = self._resolve_question(source.name, questions, assignment_map, match, force_match)
                if question is None:
                    logger.warning("No reliable question match for %s (%.2f)", source.name, match.score)
                    continue
                result = self._create_evaluation(question, student_answer, references[question])
                output = Path(output_dir) / f"{source.stem}_grade.json"
                self._storage.save_evaluation(output, self._as_payload(result))
                stored_results.append(StoredResult(source, output, result))
                logger.info("Score for %s: %s/%s", source.name, result.grade_result["final_score"], result.grade_result["max_marks"])
            except (OSError, UnicodeDecodeError, RuntimeError, ValueError) as exc:
                logger.exception("Unable to grade %s: %s", source.name, exc)
        return stored_results

    def process_submission(self, source_path: str, references: dict[str, str], output_dir: str) -> list[StoredResult]:
        """Existing pipeline behavior: retrieve one matching reference for a whole submission."""
        self._prepare_retriever(references)
        return self._process_submission_with_index(Path(source_path), references, output_dir)

    def process_directory(self, input_dir: str, references: dict[str, str], output_dir: str) -> list[StoredResult]:
        """Run the existing pipeline over all non-text submission files with one shared index."""
        self._prepare_retriever(references)
        results: list[StoredResult] = []
        for source in self._storage.list_submission_files(input_dir):
            if source.suffix.lower() not in {".txt", ".json"}:
                results.extend(self._process_submission_with_index(source, references, output_dir))
        return results

    def _process_submission_with_index(self, source: Path, references: dict[str, str], output_dir: str) -> list[StoredResult]:
        document = self.extract_document(str(source))
        self._storage.save_ocr_artifact(Path(output_dir) / f"{source.stem}_ocr.json", document)
        question_numbers = [str(index + 1) for index in range(len(references))]
        segments = self._segmenter.segment(document, question_numbers, self._ocr)
        output = Path(output_dir) / f"{source.stem}_results.json"
        results: list[StoredResult] = []
        payloads: list[dict] = []
        for segment in segments:
            student_answer = segment.text
            if not student_answer:
                continue
            question = list(references)[int(segment.question_number) - 1] if segment.question_number and int(segment.question_number) <= len(references) else None
            if question is None:
                match = self.match_reference(student_answer, references)
                question = self._accept_retrieval_match(match, list(references), force_match=False)
            if question is None:
                logger.warning("No reliable question match for a segment of %s; skipping (review required)", source.name)
                continue
            try:
                result = self._create_evaluation(question, student_answer, references[question])
            except (OSError, RuntimeError, ValueError) as exc:
                # A single segment's rubric/grading failure (e.g. RubricValidationError
                # when a question's marks can't be reliably determined) must not
                # discard the results already produced for this submission's other
                # segments.
                logger.exception("Unable to grade a segment of %s: %s", source.name, exc)
                continue
            payloads.append(self._as_pipeline_payload(result))
            results.append(StoredResult(source, output, result))
        if payloads:
            # One student submission -> one result file containing every
            # successfully graded question, instead of each segment overwriting
            # the previous one.
            self._storage.save_evaluation(output, {"student_file": source.name, "results": payloads})
        return results

    def _prepare_retriever(self, references: dict[str, str]) -> None:
        self._retriever.build([f"{question}\n{answer}" for question, answer in references.items()])

    def _read_submission(self, source: Path) -> str:
        return self._storage.read_text(source) if source.suffix.lower() in {".txt", ".json"} else self.extract_text(str(source))

    def _resolve_question(self, file_name: str, questions: list[str], assignments: dict[str, int], match: MatchResult, force_match: bool) -> str | None:
        if file_name in assignments:
            index = assignments[file_name]
            if not 0 <= index < len(questions):
                raise ValueError(f"Assignment index for {file_name} is out of range")
            logger.info("Using manual assignment for %s", file_name)
            return questions[index]
        return self._accept_retrieval_match(match, questions, force_match)

    # A top-1 candidate is only auto-accepted, when there is more than one
    # reference question and force_match isn't set, if it leads the runner-up
    # by at least this normalized margin. The margin is a *relative*
    # separation between the top-1 and top-2 scores from the existing
    # retriever.search() output (cross-encoder score when the reranker ran
    # successfully, otherwise the fused RRF score it falls back to) --
    # never the raw top-1 score interpreted on its own, since RRF/reranker
    # scores are not calibrated probabilities. 0.2 means the leader must be
    # ahead of the runner-up by at least 20% of their combined magnitude
    # (e.g. top1=8.25 vs top2=3.24 -> margin=0.44, comfortably accepted;
    # top1=1.0 vs top2=0.95 -> margin=0.026, correctly left unresolved).
    MIN_RETRIEVAL_MARGIN_RATIO = 0.2

    @staticmethod
    def _accept_retrieval_match(match: MatchResult, questions: list[str], force_match: bool) -> str | None:
        """Conservatively decide whether to accept a hybrid-retrieval match.

        Question matching priority is: explicit question identity from
        segmentation, then a manual assignment, and only then retrieval — this
        method is reached only for genuinely unresolved questions. The
        retriever's fused/reranked score is not a calibrated confidence value
        -- it may be an RRF fusion value or a cross-encoder logit depending on
        whether the reranker ran -- so it is never compared against an
        arbitrary absolute cutoff (e.g. treating a score of 0.03 as "3%
        confidence" would be meaningless either way).

        With a single reference question there is no ambiguity to resolve, so
        the top (only) candidate is always accepted. With multiple reference
        questions, the top candidate is accepted automatically when either of
        two independent kinds of "clear winner" evidence from the EXISTING
        retrieval pipeline supports it:

        1. `signals_agree` -- BM25 and dense retrieval independently ranked
           the same question #1, and the cross-encoder reranker did not
           override that consensus (see FaissRetriever.search()). This is a
           rank/order signal, immune to whatever scale or sign the final
           score happens to have, which is exactly the case that was
           previously being rejected: two (or three) independent retrieval
           methods unanimously agreeing is strong, principled evidence of a
           clear winner even when the winning score itself is small or close
           in absolute terms to the runner-up's (RRF fusion values for a
           small reference set are naturally compressed into a narrow band,
           so a magnitude/ratio check alone under-detects real agreement).
        2. Failing that, a sufficiently large *relative* top-1 vs top-2 margin
           on the final score (see MIN_RETRIEVAL_MARGIN_RATIO) -- kept as a
           secondary signal for cases where the reranker meaningfully
           separates the top-1 from the runner-up even without raw BM25/dense
           agreement.

        The caller can otherwise opt in explicitly via --force_match. If
        neither signal supports the top candidate, it is left unresolved and
        requires manual review rather than being guessed at.
        """
        if match.question is None:
            return None
        if len(questions) == 1 or force_match:
            return match.question
        if match.signals_agree:
            return match.question
        if match.runner_up_score is None:
            # No second-best evidence to compare against: we cannot tell
            # whether this was a clear win or a coin flip, so stay conservative.
            return None
        top_score, runner_up_score = match.score, match.runner_up_score
        denominator = abs(top_score) + abs(runner_up_score)
        if denominator == 0:
            return None  # both candidates scored identically (zero) -- no signal at all
        margin_ratio = (top_score - runner_up_score) / denominator
        if margin_ratio >= EvaluationService.MIN_RETRIEVAL_MARGIN_RATIO:
            return match.question
        return None

    def _create_evaluation(self, question: str, student_answer: str, reference_answer: str) -> EvaluationResult:
        grade = self.grade_answer(student_answer, reference_answer, question)
        return EvaluationResult(question, student_answer, reference_answer, grade)

    @staticmethod
    def _as_payload(result: EvaluationResult) -> dict:
        return {"question": result.question, "student_answer": result.student_answer,
                "reference_answer": result.reference_answer, "grade_result": result.grade_result}

    @staticmethod
    def _as_pipeline_payload(result: EvaluationResult) -> dict:
        return {"question": result.question, "student_answer": result.student_answer,
                "reference_answer": result.reference_answer,
                "max_marks": result.grade_result["max_marks"], "grade": result.grade_result}
