"""Logging configuration.

Named ``logging_setup`` rather than ``logging`` so modules in this package can
still ``import logging`` from the standard library without ambiguity.

Spec §9.4: dedupe drops, unresolved citations, refusals, and failures are
reportable findings. They are logged at INFO so they land in the run log by
default rather than needing a debug flag.
"""

from __future__ import annotations

import logging
from pathlib import Path

from rich.logging import RichHandler

_CONFIGURED = False


def setup_logging(
    level: str = "INFO",
    fmt: str = "rich",
    log_file: Path | None = None,
) -> logging.Logger:
    """Configure the root ``unnamed`` logger. Repeat calls are no-ops."""
    global _CONFIGURED
    logger = logging.getLogger("unnamed")

    if _CONFIGURED:
        return logger

    logger.setLevel(level)
    logger.propagate = False

    if fmt == "rich":
        handler: logging.Handler = RichHandler(rich_tracebacks=True, show_path=False)
        handler.setFormatter(logging.Formatter("%(message)s", datefmt="[%X]"))
    else:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter("%(asctime)s %(levelname)-8s %(name)s: %(message)s")
        )
    logger.addHandler(handler)

    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setFormatter(
            logging.Formatter("%(asctime)s %(levelname)-8s %(name)s: %(message)s")
        )
        logger.addHandler(file_handler)

    _CONFIGURED = True
    return logger


def get_logger(name: str) -> logging.Logger:
    """Return a child of the ``unnamed`` logger."""
    return logging.getLogger(f"unnamed.{name}")
