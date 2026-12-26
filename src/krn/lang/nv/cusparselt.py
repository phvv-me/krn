"""Host bindings for the cuSPARSELt header."""

from functools import cache
from importlib import import_module
from types import ModuleType


@cache
def bindings() -> ModuleType:
    """Return the optional NVIDIA Python API without creating a device handle."""
    try:
        return import_module("nvmath.bindings.cusparseLt")
    except (ImportError, OSError) as error:
        raise ImportError("cuSPARSELt needs nvmath.bindings.cusparseLt and libcusparseLt") from error


def get_property(kind: int) -> int:
    """Read major (0), minor (1) or patch (2) from the installed library."""
    if kind not in (0, 1, 2):
        raise ValueError("cuSPARSELt property must be 0, 1 or 2")
    api = bindings()
    try:
        return api.get_property(kind)
    except (api.cuSPARSELtError, ImportError, OSError, RuntimeError) as error:
        raise RuntimeError(f"cusparseLtGetProperty failed, check libcusparseLt: {error}") from error


def version() -> tuple[int, int, int]:
    return get_property(0), get_property(1), get_property(2)
