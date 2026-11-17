"""The driver's status and error log, kept apart from the device exception records krn writes itself.

This package imports no CUDA module, so the diagnostics are tested on a machine without a driver.
"""

from .errors import CUDAError
from .log import CAPACITY, ENTRY_POINT, DriverLog, LogState, read_log

__all__ = ["CAPACITY", "ENTRY_POINT", "CUDAError", "DriverLog", "LogState", "read_log"]
