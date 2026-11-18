"""
A half precision value computes in its own type, with nothing wider inside

`T.f16` and `T.bf16` have 65,536 codes, so a function of one such value that the device has no instruction for is a
table of its result for every code, built when the kernel is captured from the exact result rounded once to the
type: `sigmoid(x)` of an `f16` is the sigmoid rounded to `f16`, with no float32 between. An operation with a rounding
mode is the result of the type, stepped one place where the exact result lies on the other side of it: `1 / 3` toward
minus infinity and toward plus infinity are the 2 neighbors that hold a third between them. A fused product is one
rounding of the exact `a * b + c`, so `fma(x, x, -(x * x))` is the error the square made, exactly. Any other
function runs its own body in the half type; one whose body does not hold there, such as `digamma`, is refused by
name with the conversion to write.

Milestone: 2
Topics: half precision, constant tables, directed rounding, fused product
Needs: 218_numerics_compute_in_floats_of_8_bits_or_fewer
"""

import logging
from fractions import Fraction

import ml_dtypes
import numpy as np

import krn
from krn import Vector, items, kernel, math
from krn import types as T
from krn.errors import TargetError

log = logging.getLogger("219_numerics_compute_a_half_in_its_own_type")
HALVES = (np.float16, ml_dtypes.bfloat16)


@kernel
def halves[F: T.fp](
    x: Vector[F], y: Vector[F], smooth: Vector[F], low: Vector[F], high: Vector[F], rest: Vector[F]
) -> None:
    """The sigmoid of x, x / y toward each infinity, and the error of the square of x, each in the type of x."""
    for i in items(x.shape[0]):
        smooth[i] = math.sigmoid(x[i])
        low[i] = math.div(x[i], y[i], T.rd)
        high[i] = math.div(x[i], y[i], T.ru)
        rest[i] = math.fma(x[i], x[i], -(x[i] * x[i]))


@kernel
def unlisted[F: T.fp](x: Vector[F], out: Vector[F]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.digamma(x[i])


def main() -> None:
    for device in krn.devices():
        for dtype in HALVES:
            _check(device, dtype)
        _check_refusal(device)


def _check(device: krn.host.Device, dtype: type[np.generic]) -> None:
    level, name = f"[device {device.target.arch}]", np.dtype(dtype).name
    step = float(ml_dtypes.finfo(dtype).eps)
    x, y = np.array([1.0, 1.0 + step, 2.0], dtype), np.full(3, 3.0, dtype)
    smooth, low, high, rest = (np.zeros(3, dtype) for _ in range(4))
    halves[device](x, y, smooth, low, high, rest)
    wide = x.astype(np.float64)
    assert np.array_equal(smooth, (1.0 / (1.0 + np.exp(-wide))).astype(dtype)), (name, smooth)
    for index in range(3):
        third = Fraction(float(x[index])) / 3
        # the exact quotient lies between the 2 results, which are neighbors on the grid of the type, or it is both
        assert Fraction(float(low[index])) <= third <= Fraction(float(high[index])), (name, low, high)
        apart = int(high.view(np.uint16)[index]) - int(low.view(np.uint16)[index])
        assert apart == (0 if Fraction(float(low[index])) == third else 1), (name, low, high)
        square = Fraction(float(x[index])) ** 2
        assert Fraction(float(rest[index])) == square - Fraction(float(dtype(float(square)))), (name, rest)
    log.info(
        "%s in %s: sigmoid(1) is %s, 1 / 3 lies in [%s, %s], and (1 + %s) squared loses %s",
        level, name, float(smooth[0]), float(low[0]), float(high[0]), step, float(rest[1]),
    )  # fmt: skip


def _check_refusal(device: krn.host.Device) -> None:
    x = np.ones(2, np.float16)
    try:
        unlisted[device](x, np.zeros_like(x))
    except TargetError as error:
        log.info("[device %s] digamma of an f16 is refused: %s", device.target.arch, error.instead)
    else:
        raise AssertionError("expected a TargetError for a function of a half with no form")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
