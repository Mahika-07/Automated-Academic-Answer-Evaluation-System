from core.grading import GradingEngine
from domain.models import Rubric


class GeminiGrader:
    """LLM grading port implemented by the existing Gemini grader."""

    def __init__(self, api_key: str):
        self._engine = GradingEngine(api_key=api_key)

    def grade_answer(self, student_answer: str, reference_answer: str, question_text: str | None = None) -> dict:
        return self._engine.grade_answer(student_answer, reference_answer, question_text=question_text)

    def grade_rubric(self, student_answer: str, rubric: Rubric) -> dict:
        return self._engine.grade_rubric(student_answer, rubric)
