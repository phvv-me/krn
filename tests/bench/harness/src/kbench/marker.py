"""The `@setup` marker of a version file: the test its function is."""

from collections.abc import Callable

import pytest

BENCH = "bench"


def setup[**P](function: Callable[P, None]) -> Callable[P, None]:
    """Mark a function as the test of its version file: the plugin collects it and gives it one item a cell."""
    return getattr(pytest.mark, BENCH)(function)
