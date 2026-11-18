"""Functions of one half precision value, as tables built when a kernel is captured.

An `f16` or a `bf16` has 65,536 codes, so a function of one such value is a table of its result for every code: 2
bytes a code, 131,072 bytes a function. A half reads its table only where its target has no form of the function in
the type (`krn._internals.half`), so the device's own instruction comes first. The functions are the elementary ones
of the narrow floats and those of `host_values`: the gamma function and its logarithm, the sines of turns and of
degrees, and a few closed forms. Each result is computed on the host in
float64, where every half is exact, and rounded once to the type: to nearest with ties to even, an infinity past the
range, as IEEE 754 rounds a half. So `exp(x)` of an `f16` is the exponential rounded to `f16`, with no `f32` between,
and the kernel reads one word of a constant of the module (`krn._internals.nvvm.tables`).

A mode of `sqrt` or `recip` (`sqrt_rd`, `recip_ru`) is the table of the same value rounded toward its side. The
float64 root and reciprocal are rounded to nearest once, and neither lies within 2**-22 of a half it is not equal
to, so the side a float64 result falls on is the side of the exact one.

A `bf16` is the high half of a float32. A float64 is first rounded to odd in float32, the value toward zero with its
last bit set where anything was lost, so the one rounding to 16 bits that follows sees every tie as it is.
"""

from functools import cache

import numpy as np

from .dtypes import BF16, F16, Dtype
from .host_values import SPECIAL
from .tabled import UNARY

MODES = ("rd", "ru", "rz")  # the sides a mode rounds toward: minus infinity, plus infinity, zero
DIRECTED = frozenset({"sqrt", "recip"})  # the functions of one value that take a mode
NAN = {F16: 0x7E00, BF16: 0x7FC0}  # the quiet NaN of each type
# the functions of one value a half has a table for: those of the narrow floats, and the ones the standard library
# reaches (`host_values`), which the narrow floats do not take yet
FUNCTIONS = {**UNARY, **SPECIAL}


def operands(dtype: Dtype) -> np.ndarray:
    """Every value of the half type `dtype`, as float64 of shape (65536,), in the order of its codes."""
    codes = np.arange(65536, dtype=np.uint16)
    with np.errstate(invalid="ignore"):  # a signaling NaN among the codes is quieted by the conversion
        if dtype == F16:
            return codes.view(np.float16).astype(np.float64)
        return (codes.astype(np.uint32) << 16).view(np.float32).astype(np.float64)


def _toward_zero(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The bits of the float32 at or next toward zero from each float64 of `values`, and whether it lost anything.

    values: float64 of shape (n,), no NaN. The bits are uint32 of shape (n,) and the flags bool of shape (n,)."""
    with np.errstate(over="ignore"):
        nearest = values.astype(np.float32)
    wide = nearest.astype(np.float64)
    bits = nearest.view(np.uint32) - (np.abs(wide) > np.abs(values))  # a size is its bits, so one less is one down
    return bits, wide != values


def _brain_codes(values: np.ndarray, side: str) -> np.ndarray:
    """The `bf16` codes of float64 `values` rounded to nearest, or toward `side` where it names one.

    values: float64 of shape (n,), no NaN. The codes are uint16 of shape (n,)."""
    bits, lost = _toward_zero(values)
    kept, rest = bits >> 16, bits & 0xFFFF
    inexact = lost | (rest != 0)
    negative = (bits >> 31) != 0
    away = {"rd": negative, "ru": ~negative, "rz": np.zeros_like(negative)}.get(side)
    if away is None:  # to nearest: the half of the last place is 0x8000, and what was lost breaks a tie upward
        above = (rest > 0x8000) | ((rest == 0x8000) & (lost | ((kept & 1) == 1)))
        return (kept + above).astype(np.uint16)
    return (kept + (inexact & away)).astype(np.uint16)


def _half_codes(values: np.ndarray, side: str) -> np.ndarray:
    """The `f16` codes of float64 `values` rounded to nearest, or toward `side` where it names one.

    values: float64 of shape (n,), no NaN. The codes are uint16 of shape (n,)."""
    with np.errstate(over="ignore"):  # a value past the range is an infinity, and the step from the largest is one
        nearest = values.astype(np.float16)
        wide = nearest.astype(np.float64)
        down = np.where(wide > values, np.nextafter(nearest, np.float16(-np.inf)), nearest)
        upward = np.where(wide < values, np.nextafter(nearest, np.float16(np.inf)), nearest)
    toward = np.where(values < 0, upward, down)
    return {"rd": down, "ru": upward, "rz": toward}.get(side, nearest).astype(np.float16).view(np.uint16)


def codes(dtype: Dtype, values: np.ndarray, side: str = "") -> np.ndarray:
    """The codes of the half type `dtype` that float64 `values` round to: to nearest, or toward `side`.

    values: float64 of shape (n,). The codes are uint16 of shape (n,), a NaN the quiet NaN of the type."""
    missing = np.isnan(values)
    finite = np.where(missing, 0.0, values)
    found = _half_codes(finite, side) if dtype == F16 else _brain_codes(finite, side)
    return np.where(missing, np.uint16(NAN[dtype]), found).astype(np.uint16)


@cache
def table(dtype: Dtype, name: str) -> bytes | None:
    """The table of the function `name` over every code of the half type `dtype`, or None where it has none.

    The table is 65,536 words of 16 bits, least significant byte first, the word at a code the code of the result."""
    base, _, side = name.rpartition("_")
    directed = side in MODES and base in DIRECTED
    function = FUNCTIONS.get(base if directed else name)
    if function is None:
        return None
    with np.errstate(all="ignore"):
        results = np.fromiter((function(value) for value in operands(dtype)), np.float64, 65536)
    return codes(dtype, results, side if directed else "").astype("<u2").tobytes()
