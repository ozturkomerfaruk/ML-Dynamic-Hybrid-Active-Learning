"""Structured console and file logging helpers."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Any

DEFAULT_LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
DEFAULT_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def _resolve_log_level(level: str | int) -> int:
    if isinstance(level, bool):
        raise ValueError(f"Invalid log level: {level!r}")
    if isinstance(level, int):
        return level
    normalized = level.strip().upper()
    resolved = logging.getLevelName(normalized)
    if not isinstance(resolved, int):
        raise ValueError(f"Unknown log level: {level!r}")
    return resolved


def close_logger_handlers(logger: logging.Logger) -> None:
    """Flush, close, and detach all handlers attached to ``logger``."""
    for handler in list(logger.handlers):
        handler.flush()
        handler.close()
        logger.removeHandler(handler)


def setup_logger(
    name: str = "active_learning",
    level: str | int = "INFO",
    log_file: str | Path | None = None,
    console: bool = True,
    fmt: str = DEFAULT_LOG_FORMAT,
    date_fmt: str = DEFAULT_DATE_FORMAT,
    propagate: bool = False,
) -> logging.Logger:
    """Create or reconfigure a named logger with optional console and file outputs."""
    numeric_level = _resolve_log_level(level)
    logger = logging.getLogger(name)
    logger.setLevel(numeric_level)
    logger.propagate = propagate

    close_logger_handlers(logger)
    formatter = logging.Formatter(fmt=fmt, datefmt=date_fmt)

    if console:
        stream_handler = logging.StreamHandler()
        stream_handler.setLevel(numeric_level)
        stream_handler.setFormatter(formatter)
        logger.addHandler(stream_handler)

    if log_file is not None:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_path, encoding="utf-8")
        file_handler.setLevel(numeric_level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def setup_logging_from_config(
    config: Mapping[str, Any],
    name: str = "active_learning",
    root: str | Path | None = None,
) -> logging.Logger:
    """Configure a logger directly from the ``logging`` and ``paths`` YAML sections."""
    log_cfg = config.get("logging", {})
    paths_cfg = config.get("paths", {})

    level = log_cfg.get("level", "INFO")
    console = bool(log_cfg.get("console", True))
    use_file = bool(log_cfg.get("file", True))
    fmt = str(log_cfg.get("format", DEFAULT_LOG_FORMAT))
    date_fmt = str(log_cfg.get("date_format", DEFAULT_DATE_FORMAT))

    log_file: Path | None = None
    if use_file:
        logs_dir = Path(paths_cfg.get("logs", "logs"))
        if not logs_dir.is_absolute() and root is not None:
            logs_dir = Path(root) / logs_dir
        file_name = str(log_cfg.get("file_name", "active_learning.log"))
        log_file = logs_dir / file_name

    return setup_logger(
        name=name,
        level=level,
        log_file=log_file,
        console=console,
        fmt=fmt,
        date_fmt=date_fmt,
    )
