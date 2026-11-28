import logging

from .levels import logger_name

__all__ = ["get"]


def get(logger: str) -> logging.Logger:
    """The client's logger for the kernel log calls named `logger`, which is `krn.<logger>`.

    Its level filters the delivery of those records and, once kernel capture reads it, decides which calls compile in.
    Its handlers receive the records of every launch that names it, with the kernel, launch and target as extras.
    """
    return logging.getLogger(logger_name(logger))
