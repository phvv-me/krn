import operator
from collections.abc import Callable
from typing import ClassVar

import ml_dtypes
import mpmath
import numpy as np

OPERATIONS: dict[str, Callable[..., mpmath.mpf | np.float64]] = {
    "add": operator.add,
    "sub": operator.sub,
    "mul": operator.mul,
    "div": operator.truediv,
}


class Grid:
    """The values of a narrow float type by code, read from ml_dtypes, and the code a real number rounds to."""

    DTYPES: ClassVar[dict[str, type[np.generic]]] = {
        "f8e4m3fn": ml_dtypes.float8_e4m3fn,
        "f4e2m1": ml_dtypes.float4_e2m1fn,
    }
    OPERATORS = tuple(OPERATIONS)

    def __init__(self, label: str) -> None:
        bits = int(label[1])
        self.values = np.arange(1 << bits, dtype=np.uint8).view(self.DTYPES[label]).astype(np.float64)
        self.sign = 1 << (bits - 1)
        sizes = self.values[: self.sign]
        self.largest = int(np.flatnonzero(np.isfinite(sizes)).max())
        self.sizes = [mpmath.mpf(float(size)) for size in sizes[: self.largest + 1]]
        self.nan = int(np.flatnonzero(np.isnan(sizes)).max()) if np.isnan(sizes).any() else self.largest

    def placed(self, exact: mpmath.mpf, *, negative: bool) -> int:
        """The code of the value nearest the real number `exact`."""
        size = abs(exact)
        below = max(code for code, held in enumerate(self.sizes) if held <= size)
        above = min(below + 1, self.largest)
        low, high = size - self.sizes[below], self.sizes[above] - size
        nearer = below if low < high or (low == high and below % 2 == 0) or below == self.largest else above
        return nearer | (self.sign if negative else 0)

    def wanted(self, name: str, *codes: int) -> int:
        """The code that the operator `name` gives for operands given by their codes."""
        operands = [float(self.values[code]) for code in codes]
        with np.errstate(all="ignore"):
            ieee = float(OPERATIONS[name](*map(np.float64, operands)))
        if ieee != ieee:
            return self.nan
        negative = bool(np.signbit(ieee))
        if not np.isfinite(ieee) or ieee == 0 or not np.isfinite(operands).all() or 0.0 in operands:
            return self.placed(mpmath.mpf(min(abs(ieee), float(self.sizes[-1]))), negative=negative)
        with mpmath.workprec(200):
            return self.placed(OPERATIONS[name](*map(mpmath.mpf, operands)), negative=negative)


def differing(got: np.ndarray, wants: list[int] | np.ndarray) -> list[int]:
    """The indices where the codes of 2 arrays differ.

    got: a narrow float dtype or uint8, shape (n,). wants: uint8 codes or a list of them, shape (n,)."""
    return np.flatnonzero(got.view(np.uint8) != np.asarray(wants, np.uint8)).tolist()
