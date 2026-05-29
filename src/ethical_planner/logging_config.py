"""Structured JSON logging configuration.

Human-readable output goes to stderr; machine-readable JSON logs go to --log-file.

JSON log record format:
    {
        "timestamp": "2026-05-29T14:30:00.000Z",
        "level": "INFO",
        "logger": "ethical_planner.planner",
        "event": "plan_selected",
        "plan_id": "ethical_assistance_plan",
        "score": 27.5
    }

Usage:
    from ethical_planner.logging_config import setup_logging
    setup_logging(log_file=Path("audit.jsonl"))
"""
from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path


class _JsonFormatter(logging.Formatter):
    """Emit one JSON object per line, merging LogRecord.extra fields into the record."""

    def format(self, record: logging.LogRecord) -> str:
        obj: dict = {
            "timestamp": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "event": record.getMessage(),
        }
        # Merge any extra fields attached via logger.info("msg", extra={...})
        for key, val in record.__dict__.items():
            if key not in {
                "name", "msg", "args", "levelname", "levelno", "pathname",
                "filename", "module", "exc_info", "exc_text", "stack_info",
                "lineno", "funcName", "created", "msecs", "relativeCreated",
                "thread", "threadName", "processName", "process", "message",
            }:
                obj[key] = val
        return json.dumps(obj, default=str)


class _HumanFormatter(logging.Formatter):
    fmt = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"

    def __init__(self) -> None:
        super().__init__(self.fmt, datefmt="%H:%M:%S")


def setup_logging(
    log_file: Path | None = None,
    level: int = logging.INFO,
) -> None:
    """Configure logging for the ethical_planner package.

    Args:
        log_file: Optional path to a `.jsonl` file for structured audit logs.
        level:    Minimum log level (default INFO).
    """
    root = logging.getLogger("ethical_planner")
    root.setLevel(level)
    root.handlers.clear()

    # Always log human-readable output to stderr
    stderr_handler = logging.StreamHandler(sys.stderr)
    stderr_handler.setFormatter(_HumanFormatter())
    stderr_handler.setLevel(logging.WARNING)  # keep stdout clean; only warnings+ to console
    root.addHandler(stderr_handler)

    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setFormatter(_JsonFormatter())
        file_handler.setLevel(level)
        root.addHandler(file_handler)
