"""An exact reference for results on the grid of a float type: fractions placed by comparison, never by rounding.

A test of a function whose result depends on the grid of its type (a directed rounding, the next float, one rounding of
an exact value) cannot take its reference from float arithmetic, which rounds on its own. Here the exact value is a
`Fraction`, and the grid value on a side of it is found by walking the grid and comparing fractions. A half precision
grid is walked through its bits, since NumPy has no `nextafter` for `bfloat16`."""

from collections.abc import Sequence
from fractions import Fraction

import ml_dtypes
import numpy as np

from krn.runtime.host import Device

type Grid = type[np.floating]


def step(value: np.floating, *, up: bool) -> np.floating:
    """The value of the type of `value` next above or below it.

    The value is finite, or an infinity stepping inward. A half precision grid is walked through its bits, which count
    the floats of one sign upward."""
    if value.dtype in (np.float32, np.float64):
        return type(value)(np.nextafter(value, type(value)(np.inf if up else -np.inf)))
    bits = int(value.view(np.uint16))
    stepped = (1 if up else 0x8001) if value == 0 else bits + 1 if (float(value) > 0) == up else bits - 1
    return np.frombuffer(np.uint16(stepped).tobytes(), value.dtype)[0]


def placed(value: float, grid: Grid) -> np.floating:
    """A float64 value on `grid`, rounded to nearest: an infinity, a NaN and a zero keep what they are."""
    with np.errstate(all="ignore"):
        return grid(np.float64(value))


def nearest_start(exact: Fraction, grid: Grid) -> np.floating:
    """A finite value of `grid` near `exact`, from which the fraction comparisons walk to the right one."""
    try:
        near = float(exact)
    except OverflowError:
        near = np.inf if exact > 0 else -np.inf
    start = placed(near, grid)
    return step(start, up=float(start) < 0) if np.isinf(start) else start


def floor_to(exact: Fraction, grid: Grid) -> np.floating:
    """The largest value of `grid` not above `exact`, minus infinity below the most negative finite one."""
    value = nearest_start(exact, grid)
    while Fraction(float(value)) > exact:
        value = step(value, up=False)
        if np.isinf(value):
            return value
    while not np.isinf(above := step(value, up=True)) and Fraction(float(above)) <= exact:
        value = above
    return value


def ceil_to(exact: Fraction, grid: Grid) -> np.floating:
    return -floor_to(-exact, grid)


def toward(exact: Fraction, grid: Grid, side: str) -> np.floating:
    """A nonzero exact value on the side `side` of the grid."""
    if side == "down" or (side == "zero" and exact > 0):
        return floor_to(exact, grid)
    return ceil_to(exact, grid)


def past_the_largest(exact: Fraction, finite: np.floating, endless: np.floating) -> np.floating:
    """An exact value beyond the largest finite one, rounded to nearest.

    It is infinity from half a spacing past that value."""
    inner = Fraction(float(step(finite, up=float(finite) < 0)))
    edge = Fraction(float(finite)) + (Fraction(float(finite)) - inner) / 2
    return finite if abs(exact) < abs(edge) else endless


def nearest(exact: Fraction, grid: Grid) -> np.floating:
    """`exact` rounded to nearest on `grid`, as IEEE 754 rounds.

    A tie goes to the value whose last bit is even."""
    low, high = floor_to(exact, grid), ceil_to(exact, grid)
    if low == high:
        return low
    if np.isinf(low) or np.isinf(high):
        return past_the_largest(exact, high, low) if np.isinf(low) else past_the_largest(exact, low, high)
    twice, middle = 2 * exact, Fraction(float(low)) + Fraction(float(high))
    if twice != middle:
        return low if twice < middle else high
    even = int(np.array(low).view(f"u{np.dtype(grid).itemsize}")) & 1 == 0
    return low if even else high


def matches(got: np.floating, want: np.floating) -> bool:
    """Whether two values are one, with the sign of a zero; any NaN stands for any NaN."""
    return bool((np.isnan(got) and np.isnan(want)) or (got == want and np.signbit(got) == np.signbit(want)))


def mismatches(device: Device, got: np.ndarray, wants: Sequence[np.floating], count: int = 3) -> list[int]:
    """The first `count` indices where a device's results differ from the wanted values.

    `got` is an array of shape (n,) and a float dtype, and `wants` holds the n values of that dtype. A subnormal
    wanted value is passed over on a target that flushes them."""
    tiny = float(ml_dtypes.finfo(got.dtype).tiny) if device.target.denormal_flushes else 0.0
    asked = [not (0 < abs(float(want)) < tiny) for want in wants]
    return [i for i, want in enumerate(wants) if asked[i] and not matches(got[i], want)][:count]
