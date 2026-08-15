import argparse
import logging
from config.container import create_evaluation_service
from config.settings import configure_environment
from utils.logging import configure_logging

logger = logging.getLogger(__name__)


def _run_ocr(arguments: list[str]) -> None:
    parser = argparse.ArgumentParser(description="Extract text from answer files using OCR")
    parser.add_argument("--input_dir", default="data/src")
    parser.add_argument("--output_dir", default="data/output")
    parser.add_argument("--api_key", required=True)
    args = parser.parse_args(arguments)
    service = create_evaluation_service(args.api_key)
    service.extract_directory(args.input_dir, args.output_dir)


def _run_grade(arguments: list[str]) -> None:
    parser = argparse.ArgumentParser(description="Grade student answers")
    parser.add_argument("--api_key", required=True)
    parser.add_argument("--input_dir", default="data/output")
    parser.add_argument("--output_dir", default="data/results")
    parser.add_argument("--ref_file", required=True)
    parser.add_argument("--force_match", action="store_true")
    parser.add_argument("--assign", nargs=2, action="append", metavar=("FILE", "QUESTION_INDEX"))
    args = parser.parse_args(arguments)
    service = create_evaluation_service(args.api_key)
    references = service.load_references(args.ref_file)
    results = service.grade_directory(args.input_dir, args.output_dir, references, args.force_match, args.assign)
    logger.info("Completed grading %d files. Results saved to %s", len(results), args.output_dir)


def _run_pipeline(arguments: list[str]) -> None:
    parser = argparse.ArgumentParser(description="Integrated Academic Evaluation System")
    parser.add_argument("--pdf_dir", default="data/src")
    parser.add_argument("--ref_file", required=True)
    parser.add_argument("--output_dir", default="data/results")
    parser.add_argument("--api_key", required=True)
    args = parser.parse_args(arguments)
    service = create_evaluation_service(args.api_key)
    references = service.load_references(args.ref_file)
    service.process_directory(args.pdf_dir, references, args.output_dir)
    logger.info("All submissions processed successfully")


def main() -> None:
    configure_environment()
    configure_logging()
    parser = argparse.ArgumentParser(description="Academic Evaluation System")
    parser.add_argument("--mode", choices=["ocr", "grade", "pipeline", "interface"], required=True)
    args, remaining = parser.parse_known_args()
    if args.mode == "ocr":
        _run_ocr(remaining)
    elif args.mode == "grade":
        _run_grade(remaining)
    elif args.mode == "pipeline":
        _run_pipeline(remaining)
    else:
        import subprocess
        subprocess.run(["streamlit", "run", "ui/streamlit_app.py"], check=True)


if __name__ == "__main__":
    main()
