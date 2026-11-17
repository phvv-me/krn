"""Explicit precision-losing operations. `krn.fast.math.sqrt` pairs with the strict `krn.math.sqrt`, name for name."""

from krn._internals.operation import seal_all

from . import math

seal_all()  # math has registered its operations, so its rows are sealed here; the root seals every other table
__all__ = ["math"]
