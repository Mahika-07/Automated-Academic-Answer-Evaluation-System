from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ReferenceAnswer:
    question: str
    answer: str


@dataclass(frozen=True)
class MatchResult:
    question: str | None
    score: float
    # Optional second-best-candidate evidence, used only to decide whether a
    # multi-question automatic match is safe to accept (see
    # EvaluationService._accept_retrieval_match). Left as None by any caller
    # that only has a single retrieval result (e.g. existing tests/call sites
    # built before this field existed), in which case the acceptance logic
    # has no margin evidence to reason about and stays conservative.
    runner_up_question: str | None = None
    runner_up_score: float | None = None
    # Whether BM25 and dense retrieval independently ranked this same
    # question #1, AND the cross-encoder reranker left that consensus winner
    # on top rather than overriding it (see FaissRetriever.search()). This is
    # a rank/order-based signal, not a score magnitude, so it is meaningful
    # regardless of whether `score` above is an RRF fusion value or a
    # cross-encoder logit. Defaults to False (conservative) for any caller
    # that predates this field.
    signals_agree: bool = False


@dataclass(frozen=True)
class EvaluationResult:
    question: str
    student_answer: str
    reference_answer: str
    grade_result: dict[str, Any]


@dataclass(frozen=True)
class StoredResult:
    source: Path
    output: Path
    result: EvaluationResult


@dataclass(frozen=True)
class OcrLine:
    # The current Gemini OCR integration (core/pdf_ocr.py) only returns
    # transcript text -- it does not provide real per-line coordinates or a
    # calibrated confidence score. Those fields were previously carried as
    # always-None placeholders; they have been removed entirely rather than
    # kept as unused/misleading fields. If a future OCR provider genuinely
    # produces per-line geometry or confidence, reintroduce them then.
    text: str


@dataclass(frozen=True)
class OcrPage:
    page_number: int
    lines: tuple[OcrLine, ...]


@dataclass(frozen=True)
class OcrDocument:
    text: str
    pages: tuple[OcrPage, ...]
    created_at: str
    model_version: str


@dataclass(frozen=True)
class AnswerSegment:
    question_number: str | None
    text: str
    page_numbers: tuple[int, ...]
    confidence: float
    method: str


@dataclass(frozen=True)
class RubricCriterion:
    criterion_id: str
    description: str
    marks: int


@dataclass(frozen=True)
class Rubric:
    question: str
    max_marks: int
    criteria: tuple[RubricCriterion, ...]
