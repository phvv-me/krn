from fractions import Fraction

import numpy as np

type Grid = type[np.floating]


def step(value: np.floating, *, up: bool) -> np.floating:
    """The value of the type of `value` next above or below it."""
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
    """An exact value beyond the largest finite one, rounded to nearest."""
    inner = Fraction(float(step(finite, up=float(finite) < 0)))
    edge = Fraction(float(finite)) + (Fraction(float(finite)) - inner) / 2
    return finite if abs(exact) < abs(edge) else endless


def nearest(exact: Fraction, grid: Grid) -> np.floating:
    """`exact` rounded to nearest on `grid`, as IEEE 754 rounds."""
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
