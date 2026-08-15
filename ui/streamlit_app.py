import os
import tempfile
from pathlib import Path

import streamlit as st

from config.container import create_evaluation_service
from core.grading import GradingError
from core.pdf_ocr import OCRProcessingError
from utils.logging import configure_logging

configure_logging()
st.title("📝 Academic Answer Evaluation System")
api_key = st.text_input("Enter your Gemini API Key:", type="password")
tab1, tab2 = st.tabs(["OCR Text Extraction", "Answer Grading"])

with tab1:
    st.header("OCR Text Extraction")
    uploaded_file = st.file_uploader("Upload an image or PDF", type=["jpg", "jpeg", "png", "pdf"])
    if uploaded_file and api_key and st.button("Extract Text"):
        temp_path = None
        with st.spinner("Extracting text..."):
            try:
                with tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded_file.name).suffix) as temp_file:
                    temp_file.write(uploaded_file.getvalue())
                    temp_path = temp_file.name
                extracted_text = create_evaluation_service(api_key).extract_text(temp_path)
                st.text_area("Extracted Text", extracted_text, height=400)
                st.download_button("Download as Text", extracted_text, "extracted_text.txt", "text/plain")
            except OCRProcessingError as exc:
                st.error(f"Error processing file: {exc}")
            finally:
                if temp_path and os.path.exists(temp_path):
                    os.unlink(temp_path)

with tab2:
    st.header("Answer Grading")
    question_text = st.text_area("Question Text (including mark allocation if any):", height=100)
    reference_answer = st.text_area("Reference Answer:", height=200)
    student_answer = st.text_area("Student Answer:", height=200)
    if st.button("Grade Answer") and api_key and reference_answer and student_answer:
        with st.spinner("Grading answer..."):
            try:
                result = create_evaluation_service(api_key).grade_answer(student_answer, reference_answer, question_text)
                st.subheader(f"Score: {result['final_score']}/{result['max_marks']}")
                st.write(f"**Maximum Marks:** {result['max_marks']}")
                st.write("**LLM Score:** ", result["llm_score"])
                st.write("**Keyword Match Score:** ", result["keyword_match_score"])
                st.write("**Matched Keywords:** ", ", ".join(result["matched_keywords"]))
                st.write("**Feedback:**")
                st.write(result["llm_feedback"])
            except GradingError as exc:
                st.error(f"Unable to grade the answer: {exc}")
