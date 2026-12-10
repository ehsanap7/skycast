"""Logging setup shared by the Prefect flows."""

import logging

from prefect.settings import get_current_settings


def level_extra_loggers() -> None:
    """Give forwarded project loggers Prefect's log level, which Prefect does not copy."""
    logging_settings = get_current_settings().logging
    for name in logging_settings.extra_loggers:
        logging.getLogger(name).setLevel(logging_settings.level)
