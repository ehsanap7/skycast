"""Tests for the logging setup of Prefect flows."""

import logging

from prefect.settings import (
    PREFECT_LOGGING_EXTRA_LOGGERS,
    PREFECT_LOGGING_LEVEL,
    temporary_settings,
)

from skycast.prefect_logging import level_extra_loggers


def test_forwarded_project_loggers_get_prefect_level() -> None:
    """Loggers sent to the Prefect server keep their info lines."""
    name = "sample.forwarded"
    updates = {PREFECT_LOGGING_EXTRA_LOGGERS: name, PREFECT_LOGGING_LEVEL: "INFO"}
    with temporary_settings(updates=updates):
        level_extra_loggers()

    assert logging.getLogger(name).level == logging.INFO
