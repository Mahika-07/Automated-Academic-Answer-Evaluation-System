"""Backward-compatible wrapper for the pipeline CLI use case."""

import sys

from cli.main import _run_pipeline


def main() -> None:
    _run_pipeline(sys.argv[1:])


if __name__ == "__main__":
    main()
