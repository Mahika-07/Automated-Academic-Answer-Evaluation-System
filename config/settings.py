import os


def configure_environment() -> None:
    """Set process-wide defaults required by the existing ML dependencies."""
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
