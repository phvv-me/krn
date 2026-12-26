"""Host bindings for the hipSPARSELt header."""

import ctypes
from ctypes.util import find_library
from functools import cache


@cache
def bindings() -> ctypes.CDLL:
    """Load the ROCm shared library on first use."""
    try:
        library = ctypes.CDLL(find_library("hipsparselt") or "libhipsparselt.so")
        library.hipsparseLtGetProperty.argtypes = (ctypes.c_int, ctypes.POINTER(ctypes.c_int))
        library.hipsparseLtGetProperty.restype = ctypes.c_int
    except (OSError, AttributeError) as error:
        raise ImportError("hipSPARSELt needs libhipsparselt with hipsparseLtGetProperty") from error
    return library


def get_property(kind: int) -> int:
    """Read major (0), minor (1) or patch (2) without a device handle."""
    if kind not in (0, 1, 2):
        raise ValueError("hipSPARSELt property must be 0, 1 or 2")
    value = ctypes.c_int()
    if status := bindings().hipsparseLtGetProperty(kind, ctypes.byref(value)):
        raise RuntimeError(f"hipsparseLtGetProperty failed with status {status}")
    return value.value


def version() -> tuple[int, int, int]:
    return get_property(0), get_property(1), get_property(2)
