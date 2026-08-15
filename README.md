
````markdown
# Automated Academic Answer Evaluation System (AAES)

An automated academic answer evaluation system that processes student answer sheets, identifies the corresponding questions, retrieves the relevant reference material, and evaluates answers using rubric-based LLM grading.

The system is designed to make grading more structured and explainable by separating OCR, question matching, retrieval, rubric evaluation, and final score calculation.

---

## 🚀 Overview
cd ~/Downloads/Automated-Academic-Answer-Evaluation-System-final
The system takes student answer images/PDFs and evaluates them against a reference question paper and marking scheme.

### Pipeline

Student Answer
↓
OCR
↓
Question Segmentation
↓
Hybrid Question Retrieval
├── BM25
├── Dense Embeddings + FAISS
└── Reciprocal Rank Fusion (RRF)
↓
Cross-Encoder Reranking
↓
Question Matching
↓
Rubric Construction
↓
LLM Criterion-Level Evaluation
↓
Python Validation & Score Calculation
↓
Structured Evaluation Result

---

## ✨ Key Features

### 1. Structured OCR

Student answer images are processed using Google Gemini to produce structured OCR output.

The OCR pipeline:

- Extracts the student's answer text
- Preserves the original wording and spelling
- Preserves scientific notation and symbols
- Performs a second refinement pass
- Removes model-generated commentary from the final transcript
- Stores the result as structured JSON
- Caches OCR results for reuse

The system intentionally does not store bounding boxes or OCR confidence values because the current evaluation pipeline does not use them.

---

### 2. Question Segmentation

Student answers are divided into question-level segments.

The system uses:

1. Regex-based question detection
2. Layout-independent detection
3. Constrained LLM fallback when necessary

The LLM fallback is constrained to the known question numbers so that it cannot invent questions outside the reference document.

If a question number is confidently detected, retrieval can be skipped and the answer can be directly associated with that question.

---

### 3. Hybrid Retrieval

When the question number cannot be reliably determined from the answer sheet, the system uses hybrid retrieval to identify the most relevant reference question.

It combines:

#### BM25

A lexical retrieval method that finds documents based on matching terms.

#### Dense Embeddings

Semantic representations are generated using a sentence-transformer model and indexed using FAISS.

#### Reciprocal Rank Fusion (RRF)

BM25 and dense retrieval rankings are combined using Reciprocal Rank Fusion.

This allows the system to use both:

- exact/lexical matches
- semantic similarity

instead of depending on only one retrieval method.

---

### 4. Cross-Encoder Reranking

The top candidates produced by hybrid retrieval are reranked using a cross-encoder.

This provides a second-stage semantic comparison between:

```text
Student Answer ↔ Reference Question
````

The reranked result is used as the final retrieval candidate.

---

### 5. Safe Question Matching

The system does not blindly accept the top retrieval result.

For multiple reference questions, a candidate can be automatically accepted when there is strong retrieval evidence, including agreement between independent retrieval signals.

The system also retains safeguards for ambiguous cases.

Manual options are available through:

* `--force_match`
* `--assign`

This prevents the system from silently making arbitrary question assignments when retrieval evidence is insufficient.

---

### 6. Rubric-Based Grading

After the correct question is identified, the system constructs a rubric from the reference marking scheme.

The LLM evaluates the student's answer against individual criteria rather than directly deciding the final mark.

For each criterion, the system records:

* Criterion ID
* Awarded marks
* Evidence from the student answer
* Reason for the decision

Example:

```json
{
  "criterion_id": "C1",
  "awarded": 1,
  "evidence": "changes from +1 to +2",
  "reason": "The student correctly identifies the change in sulfur's oxidation number."
}
```

---

### 7. Python-Based Score Calculation

The LLM does not determine the final score directly.

Instead:

```text
LLM
 ↓
Criterion-level awards
 ↓
Python validation
 ↓
Python calculates total
 ↓
Final score
```

Python validates the LLM response against the rubric before calculating the final total.

The final score is capped at the maximum marks available for the question.

This prevents issues such as:

* invalid criterion IDs
* duplicate criteria
* marks above the criterion maximum
* malformed JSON
* invalid/boolean mark values
* totals exceeding the question's maximum marks

The previous keyword-based scoring mechanism is no longer used to calculate the final score.

---

## 🧠 Architecture

```text
                    ┌─────────────────────┐
                    │   Student Answers   │
                    │  Images / Documents │
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │     Gemini OCR      │
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │ Question Segmentation│
                    └──────────┬──────────┘
                               │
                  ┌────────────┴────────────┐
                  │                         │
          Question identified        Question unresolved
                  │                         │
                  │                         ▼
                  │              ┌────────────────────┐
                  │              │   Hybrid Retrieval │
                  │              │                    │
                  │              │ BM25 + Dense/FAISS│
                  │              │        ↓           │
                  │              │       RRF          │
                  │              │        ↓           │
                  │              │ Cross-Encoder      │
                  │              └─────────┬──────────┘
                  │                        │
                  └────────────┬───────────┘
                               ▼
                    ┌─────────────────────┐
                    │ Reference Question  │
                    │     + Rubric        │
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │   Gemini Grading    │
                    │ Criterion by         │
                    │ Criterion            │
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │ Python Validation &  │
                    │ Score Calculation    │
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │ Structured JSON     │
                    │ Result + Feedback   │
                    └─────────────────────┘
```

---

## 🛠️ Tech Stack

### Programming Language

* Python

### AI / LLM

* Google Gemini
* Google GenAI SDK

### OCR

* Gemini multimodal OCR

### Retrieval

* BM25
* Sentence Transformers
* FAISS
* Reciprocal Rank Fusion (RRF)
* Cross-Encoder

### Data / Storage

* JSON
* Content-hash based OCR caching

### Interface

* Streamlit
* Command-line interface (CLI)

### Testing

* Python `unittest`

---

## 📂 Project Structure

```text
Automated-Academic-Answer-Evaluation-System/
│
├── main.py
│
├── cli/
│   └── main.py
│
├── config/
│   ├── container.py
│   └── settings.py
│
├── core/
│   ├── pdf_ocr.py
│   ├── grading.py
│   └── ref_converter.py
│
├── adapters/
│   ├── gemini_ocr.py
│   ├── gemini_grader.py
│   ├── pdf_reference_importer.py
│   └── faiss_retriever.py
│
├── domain/
│   ├── models.py
│   └── ports.py
│
├── services/
│   ├── evaluation_service.py
│   └── segmentation_service.py
│
├── storage/
│   └── file_repository.py
│
├── ui/
│   └── streamlit_app.py
│
├── tests/
│
├── data/
│   ├── answers/
│   ├── questions/
│   ├── output/
│   └── results/
│
├── requirements.txt
└── README.md
```

---

## ⚙️ Setup

### 1. Create a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure the Gemini API key

Set the API key as an environment variable:

```bash
export GEMINI_API_KEY="YOUR_GEMINI_API_KEY"
```

The key can then be passed to the CLI using:

```bash
--api_key "$GEMINI_API_KEY"
```

---

## ▶️ Running the System

### OCR Student Answers

Place student answer files inside:

```text
data/answers/
```

Then run:

```bash
python main.py --mode ocr \
  --api_key "$GEMINI_API_KEY" \
  --input_dir data/answers \
  --output_dir data/output
```

The OCR results are stored as:

```text
data/output/
├── Answer1_ocr.json
├── Answer2_ocr.json
└── Answer3_ocr.json
```

---

### Grade Student Answers

After OCR processing and reference preparation:

```bash
python main.py --mode grade \
  --api_key "$GEMINI_API_KEY" \
  --ref_file data/questions/Sample_Qns.json \
  --input_dir data/output \
  --output_dir data/results
```

Results are written to the results directory.

---

### Integrated Pipeline

The CLI also supports an integrated pipeline mode:

```bash
python main.py --mode pipeline \
  --api_key "$GEMINI_API_KEY" \
  --ref_file data/questions/Sample_Qns.json \
  --pdf_dir data/answers \
  --output_dir data/results
```

---

### Streamlit Interface

Launch the web interface with:

```bash
python main.py --mode interface
```

---

## 🔧 Advanced Matching Options

### Force a Retrieval Match

If retrieval is ambiguous:

```bash
python main.py --mode grade \
  --api_key "$GEMINI_API_KEY" \
  --ref_file data/questions/Sample_Qns.json \
  --input_dir data/output \
  --output_dir data/results \
  --force_match
```

### Manually Assign an Answer

Specific files can be assigned to questions:

```bash
python main.py --mode grade \
  --api_key "$GEMINI_API_KEY" \
  --ref_file data/questions/Sample_Qns.json \
  --input_dir data/output \
  --output_dir data/results \
  --assign "Answer1_ocr.json" 1
```

---

## 🧪 Testing

The project contains a dependency-light regression test suite using Python's standard `unittest` framework.

Run:

```bash
python -m unittest discover -s tests -v
```

### Current test status

```text
Ran 97 tests
OK
```

The test suite covers:

* Question matching and ambiguity handling
* BM25 retrieval
* Dense retrieval
* RRF
* Cross-encoder/reranking behavior
* Retrieval score validation
* Embedding cache behavior
* OCR storage
* OCR commentary removal
* OCR content preservation
* Scientific notation preservation
* Rubric construction
* Rubric schema validation
* Python-based score calculation
* Prevention of keyword-score blending
* Reference mark allocation
* Question segmentation
* Existing UI/result contracts
* Error handling and fallback behavior

---

## 📊 Example Evaluation

For a sample dataset containing three questions, the complete pipeline successfully processed and graded all three student submissions.

Example results:

```text
Answer 1 → 0/3
Answer 2 → 1/4
Answer 3 → 4/4
```

The generated result contains:

* Question
* Student answer
* Reference answer
* Maximum marks
* Criterion-level awards
* Evidence
* Feedback
* Final score

---

## 💾 Caching

OCR artifacts and embeddings are cached to avoid unnecessary repeated computation.

OCR cache validity is based on:

```text
Source file content
+
OCR model version
```

Embedding cache validity similarly accounts for the document content and embedding model version.

This prevents stale results from being reused after the source document or model changes.

---

## 🛡️ Error Handling

The system explicitly handles several failure cases:

* Invalid OCR responses
* Empty LLM responses
* Invalid rubric JSON
* Unknown criterion IDs
* Duplicate criterion awards
* Awards above criterion maximum
* Invalid mark values
* Ambiguous mark allocations
* Ambiguous question retrieval
* Non-finite embedding/reranker scores
* Corrupted cache files
* Unresolved question segmentation

When retrieval evidence is insufficient, the system can leave the question unresolved instead of silently making an arbitrary assignment.

---

## 🔮 Future Improvements

Possible future extensions include:

* Batch processing dashboards for large classes
* CSV/Excel result export
* LMS integration
* Persistent FAISS index storage
* Better handling of complex multi-question answer layouts
* Human-review workflows for ambiguous answers
* Evaluation on larger and more diverse datasets

---

## ⚠️ Limitations

The system currently depends on:

* Gemini API availability
* Quality of the input scans/images
* Quality of the reference marking scheme
* Accuracy of OCR and question segmentation
* Availability of the embedding and reranking models

LLM-based grading can also require human review for ambiguous or subjective marking schemes.

The system therefore focuses on **structured, explainable automated grading**, rather than claiming that every grading decision is universally correct.

---

## 📌 Design Principles

The system follows several important principles:

### Separate retrieval from grading

Retrieval determines **which question** the student answered.

Grading determines **how well the student answered it**.

### Use the LLM for semantic judgment, not arithmetic

Gemini evaluates individual rubric criteria.

Python validates the response and calculates the final mark.

### Prefer evidence over arbitrary thresholds

Retrieval decisions use multiple independent signals rather than treating an RRF score as a probability.

### Fail safely

When the system cannot confidently determine a question or validate a grading response, it does not silently invent a result.

---