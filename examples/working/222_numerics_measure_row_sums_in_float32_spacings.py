"""
Row sums and means are measured in float32 spacings against an exact rational sum, not against a float64 result

The reference is `fractions.Fraction`, which adds the float32 inputs exactly, so it is independent of both the device
and NumPy's float64 arithmetic. A result is measured in the spacing of float32 at the exact value, the unit that a
correctly rounded result is off by at most one half of. The bound for an 11-term sum of positive values is the number of
terms minus one, the textbook worst case for recursive summation in float32; a mean inherits the same bound, since the
division by 11 adds at most half a spacing. Each of the 300 rows is measured, and the worst row is logged with its
distance. The reference also checks the rounding it relies on: 0.75 times 2**-149 rounds to the smallest subnormal.

Milestone: 2
Topics: ULP error, exact references, reductions, means, subnormal rounding
Needs: 210_numerics_sum_rows_with_explicit_accumulators
"""

import logging
from fractions import Fraction

import numpy as np

import krn
from krn import block, kernel, zeros
from krn import types as T

log = logging.getLogger("222_numerics_measure_row_sums_in_float32_spacings")
SEED = 0
ROWS, COLS = 300, 11
BOUND = COLS - 1  # float32 spacings, the textbook bound for an 11-term recursive sum of positive terms


@kernel
def row_sum(x, out) -> None:
    rows, cols = block.tile(1, 16)
    total = zeros(T.f32, 1, 1)
    total += x[rows, cols].sum(axis=1, keepdims=True)
    out[rows, slice(0, 1)] = total


@kernel
def row_mean(x, out) -> None:
    rows, cols = block.tile(1, 16)
    total = zeros(T.f32, 1, 1)
    total += x[rows, cols].mean(axis=1, keepdims=True)
    out[rows, slice(0, 1)] = total


def spacing_at(exact: Fraction) -> Fraction:
    """The float32 spacing at `exact`, the gap to the next float32 above it, as an exact rational."""
    value = np.float32(float(exact))
    return Fraction(float(np.nextafter(value, np.float32(np.inf)) - value))


def ulps(actual: np.ndarray, exacts: list[Fraction]) -> list[float]:
    """Each row's distance from its exact value, in float32 spacings at that value."""
    return [float(abs(Fraction(float(a)) - exact) / spacing_at(exact)) for a, exact in zip(actual, exacts, strict=True)]


def main() -> None:
    rng = np.random.default_rng(SEED)
    x = rng.uniform(0.5, 1.5, (ROWS, COLS)).astype(np.float32)
    sums = [sum((Fraction(float(v)) for v in row), Fraction(0)) for row in x]
    means = [total / COLS for total in sums]
    subnormal = np.float32(float(Fraction(3, 4) * Fraction(2) ** -149))
    assert subnormal == np.float32(2.0**-149), "the reference rounds 0.75 * 2**-149 to the smallest subnormal"
    log.info(
        "seed %d, %d rows of %d positive f32 values; the reference rounds 0.75 * 2**-149 to 2**-149", SEED, ROWS, COLS
    )
    for device in krn.devices():
        check(device, x, sums, means)


def check(device: krn.host.Device, x: np.ndarray, sums: list[Fraction], means: list[Fraction]) -> None:
    with device:
        level = f"[device {device.target.arch}]"
        total = np.zeros((ROWS, 1), np.float32)
        row_sum(x, total)
        worst_sum = max(ulps(total.ravel(), sums))
        assert worst_sum <= BOUND, f"row sum is {worst_sum:.2f} spacings from exact, above {BOUND}"
        log.info("%s row sums: worst %.2f float32 spacings from the exact sum, bound %d", level, worst_sum, BOUND)

        mean = np.zeros((ROWS, 1), np.float32)
        row_mean(x, mean)
        worst_mean = max(ulps(mean.ravel(), means))
        assert worst_mean <= BOUND, f"row mean is {worst_mean:.2f} spacings from exact, above {BOUND}"
        log.info("%s row means: worst %.2f float32 spacings from the exact mean, bound %d", level, worst_mean, BOUND)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
