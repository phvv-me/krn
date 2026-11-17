"""Logging from inside kernels: the public `get`, and the host side of the device ring behind it.

Only `get` is public. The modules beside this one (drain, ring, record, sites, levels) are the runtime and are not part
of the surface: a client never holds a ring, a drain or a site table.
"""

import logging

from .levels import logger_name

__all__ = ["get"]


def get(logger: str) -> logging.Logger:
    """The client's logger for the kernel log calls named `logger`, which is `krn.<logger>`.

    Its level filters the delivery of those records and, once kernel capture reads it, decides which calls compile in.
    Its handlers receive the records of every launch that names it, with the kernel, launch and target as extras.
    """
    return logging.getLogger(logger_name(logger))
