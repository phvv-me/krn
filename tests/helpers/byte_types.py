"""The number types below a byte that no host library names, for tests/integration/test_byte_types.py.

A host array of one is a record of the one byte that holds each element, its field named after the type: an int8
or a uint8 that holds the value of an integer, and a uint8 that holds the code of a float. The references here are
mpmath's value of each function and the grid of values a float's codes hold.
"""

import mpmath
import numpy as np

from krn.quantization import FloatFormat, Special

NAMES = ("exp", "log", "sqrt", "sin", "tanh")
EXACT = {name: getattr(mpmath, name) for name in (*NAMES, "asinh")}  # asinh is the function a `via=` is held on
WHOLE = {"u3": (3, False), "u5": (5, False), "u6": (6, False), "u7": (7, False)} | {
    f"i{bits}": (bits, True) for bits in (1, 3, 5, 6, 7)
}
FLOATS = {
    "f3e1m1": (1, 1), "f4e1m2": (1, 2), "f5e1m3": (1, 3), "f5e2m2": (2, 2), "f5e3m1": (3, 1), "f6e4m1": (4, 1),
    "f7e2m4": (2, 4), "f7e3m3": (3, 3), "f7e4m2": (4, 2), "f7e5m1": (5, 1),
}  # fmt: skip


def span(label: str) -> tuple[int, int]:
    """The least and the largest value of the integer type `label`."""
    bits, signed = WHOLE[label]
    low = -(1 << (bits - 1)) if signed else 0
    return low, low + (1 << bits) - 1


def wrapped(values: np.ndarray, label: str) -> np.ndarray:
    """int64 values of any shape reduced to the integer type `label`, as its arithmetic wraps them."""
    low, high = span(label)
    return (values - low) % (high - low + 1) + low


def held_integers(label: str) -> np.ndarray:
    """Every value of the integer type `label`: a record of one int8 or uint8 byte, shape (2**bits,)."""
    low, high = span(label)
    plain = np.arange(low, high + 1).astype(np.int8 if low else np.uint8)
    return plain.view(np.dtype([(label, plain.dtype)]))


def nearest(name: str, value: int, label: str) -> int | None:
    """The function `name` of an integer rounded to the nearest one, or None where `label` holds none."""
    if name == "log" and value <= 0:
        return None
    with mpmath.workdps(40):
        exact = EXACT[name](mpmath.mpf(value))
    low, high = span(label)
    return int(mpmath.nint(exact)) if mpmath.im(exact) == 0 and low <= mpmath.nint(exact) <= high else None


def grid(label: str) -> np.ndarray:
    """The value of each code of the float `label`, float64 of shape (2**bits,)."""
    return np.array(FloatFormat(*FLOATS[label], special=Special.NONE).table)


def codes(label: str) -> np.ndarray:
    """Every code of the float `label`: a record of one uint8 byte, shape (2**bits,)."""
    return np.arange(grid(label).size, dtype=np.uint8).view(np.dtype([(label, np.uint8)]))


def results(name: str, values: np.ndarray) -> np.ndarray:
    """The function `name` of each value of a grid, float64 of shape (n,).

    A NaN stands where the result is no real number inside the grid."""
    with mpmath.workdps(40):
        exact = [EXACT[name](mpmath.mpf(float(value))) for value in values]
    inside = [mpmath.im(found) == 0 and values.min() <= found <= values.max() for found in exact]
    return np.array([float(mpmath.re(found)) if held else np.nan for found, held in zip(exact, inside, strict=True)])


def steps(got: np.ndarray, want: np.ndarray, values: np.ndarray) -> float:
    """The largest distance from `got` to `want`, float64 of shape (n,), in gaps of the grid `values`.

    The gap is the one around each wanted value."""
    ordered = np.unique(values)
    above = np.minimum(np.searchsorted(ordered, want, "right"), ordered.size - 1)
    return float(np.max(np.abs(got - want) / (ordered[above] - ordered[above - 1])))


def held_sums(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Seeded pairs of codes whose sum the grid `values` holds: 2 int64 index arrays of shape (n,)."""
    rng = np.random.default_rng(3)
    left, right = rng.integers(0, values.size, 512), rng.integers(0, values.size, 512)
    held = np.isin(values[left] + values[right], values)
    return left[held], right[held]
