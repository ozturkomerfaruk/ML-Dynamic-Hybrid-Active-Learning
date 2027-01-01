"""Unit tests for console and file logging infrastructure."""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

from src.utils.config import DEFAULT_CONFIG_PATH, load_config
from src.utils.logging_utils import (
    close_logger_handlers,
    setup_logger,
    setup_logging_from_config,
)


def test_setup_logger_writes_to_file_and_respects_level(tmp_path: Path) -> None:
    log_path = tmp_path / "logs" / "test_run.log"
    logger = setup_logger(
        name="test_al_logger_file",
        level="INFO",
        log_file=log_path,
        console=False,
    )
    try:
        logger.debug("debug should be filtered")
        logger.info("info message recorded")
        logger.warning("warning message recorded")
    finally:
        close_logger_handlers(logger)

    content = log_path.read_text(encoding="utf-8")
    assert "debug should be filtered" not in content
    assert "info message recorded" in content
    assert "warning message recorded" in content


def test_setup_logger_reconfiguration_does_not_duplicate_handlers(tmp_path: Path) -> None:
    log_path = tmp_path / "reconfig.log"
    logger = setup_logger(
        name="test_al_logger_idempotent",
        level="INFO",
        log_file=log_path,
        console=True,
    )
    assert len(logger.handlers) == 2

    logger = setup_logger(
        name="test_al_logger_idempotent",
        level="DEBUG",
        log_file=log_path,
        console=True,
    )
    try:
        assert len(logger.handlers) == 2
        assert logger.level == logging.DEBUG
    finally:
        close_logger_handlers(logger)


def test_setup_logging_from_config(tmp_path: Path) -> None:
    config = load_config(DEFAULT_CONFIG_PATH)
    logger = setup_logging_from_config(
        config,
        name="test_al_logger_from_config",
        root=tmp_path,
    )
    try:
        logger.info("configured from yaml")
    finally:
        close_logger_handlers(logger)

    expected_log = tmp_path / config["paths"]["logs"] / config["logging"]["file_name"]
    assert expected_log.is_file()
    assert "configured from yaml" in expected_log.read_text(encoding="utf-8")


def test_setup_logger_rejects_invalid_level() -> None:
    with pytest.raises(ValueError):
        setup_logger(name="test_al_logger_bad", level="NOT_A_LEVEL", console=False)
