"""
src/utils/logging.py — Rich-based structured logger.

Provides a factory function that creates colour-coded, consistent
loggers for every module in the project.  Log messages are
simultaneously written to stdout (via rich) and to a per-run log
file under ``LOG_DIR``.

Example
-------
>>> from src.utils.logging import get_logger
>>> logger = get_logger(__name__)
>>> logger.info("Training started")
[21:00:00] INFO     src.tracking.tracker  Training started
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

from rich.console import Console
from rich.logging import RichHandler

from src.config import settings

# Shared rich console used by all handlers
_console = Console(stderr=False)


def get_logger(name: str, run_id: str | None = None) -> logging.Logger:
    """
    Create or retrieve a named logger with Rich formatting.

    Parameters
    ----------
    name : str
        Logger name, typically ``__name__``.
    run_id : str | None
        Optional MLflow run ID; if provided, also writes logs to
        ``{settings.log_dir}/{run_id}.log``.

    Returns
    -------
    logging.Logger
        Configured logger instance.
    """
    logger = logging.getLogger(name)

    # Avoid adding duplicate handlers on repeated calls
    if logger.handlers:
        return logger

    logger.setLevel(getattr(logging, settings.log_level))

    # ── Rich handler (stdout) ─────────────────────────────────
    rich_handler = RichHandler(
        console=_console,
        show_time=True,
        show_level=True,
        show_path=True,
        rich_tracebacks=True,
        markup=True,
    )
    rich_handler.setFormatter(logging.Formatter("%(message)s", datefmt="[%H:%M:%S]"))
    logger.addHandler(rich_handler)

    # ── File handler (per-run log) ────────────────────────────
    if run_id:
        log_dir = Path(settings.log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_dir / f"{run_id}.log", encoding="utf-8")
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(
            logging.Formatter(
                fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            )
        )
        logger.addHandler(file_handler)

    return logger
