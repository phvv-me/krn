import logging

from .levels import logger_name

__all__ = ["get"]


def get(logger: str) -> logging.Logger:
    """The client's logger for the kernel log calls named `logger`, which is `krn.<logger>`."""
    return logging.getLogger(logger_name(logger))
