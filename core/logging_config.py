"""Shared logging configuration for command-line and UI entry points."""

import logging


def configure_logging(level: int = logging.INFO) -> None:
    """Configure logging once without changing handlers created by the host."""
    root = logging.getLogger()
    if not root.handlers:
        logging.basicConfig(
            level=level,
            format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        )
    else:
        root.setLevel(level)
