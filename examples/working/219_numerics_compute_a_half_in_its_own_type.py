"""
A half precision value takes its device's own half function, or computes through float32 once

A function of a `T.f16` or a `T.bf16` value is the row its device has for the type: Metal's half functions on the
Apple GPU, the definitions of NVIDIA's CUDA headers on a card, and elsewhere the float32 function rounded once, which
lies within one place of the exact value (`exp`, `log`, `sqrt`, `sin`, `cos`; the gate is 5 places). An operation
with a rounding mode is the result of the type, stepped one place where the exact result lies on the other side of
it: `1 / 3` toward minus infinity and toward plus infinity are the 2 neighbors that hold a third between them.
A fused product is one rounding of the exact `a * b + c`, so `fma(x, x, -(x * x))` is the error the square made,
exactly. A function with no row for the type, such as `digamma`, computes in float32 and rounds once to the half,
and the kernel is warned when it is compiled.

Milestone: 2
Topics: half precision, emulated types, directed rounding, fused product
Needs: 218_numerics_compute_in_floats_of_8_bits_or_fewer
"""

import logging
import warnings
from fractions import Fraction

import ml_dtypes
import numpy as np

import krn
from krn import Vector, items, kernel, math
from krn import types as T

log = logging.getLogger("219_numerics_compute_a_half_in_its_own_type")
HALVES = (np.float16, ml_dtypes.bfloat16)


@kernel
def halves[F: T.fp](
    x: Vector[F], y: Vector[F], smooth: Vector[F], low: Vector[F], high: Vector[F], rest: Vector[F]
) -> None:
    """The sigmoid of x, x / y toward each infinity, and the error of the square of x, each in the type of x."""
    for i in items(x):
        smooth[i] = math.sigmoid(x[i])
        low[i] = math.div(x[i], y[i], T.rd)
        high[i] = math.div(x[i], y[i], T.ru)
        rest[i] = math.fma(x[i], x[i], -(x[i] * x[i]))


@kernel
def unlisted[F: T.fp](x: Vector[F], out: Vector[F]) -> None:
    for i in items(x):
        out[i] = math.digamma(x[i])


def main() -> None:
    for device in krn.devices():
        for dtype in HALVES:
            _check(device, dtype)
        _check_emulated(device)


def _check(device: krn.host.Device, dtype: type[np.generic]) -> None:
    with device:
        level, name = f"[device {device.target.arch}]", np.dtype(dtype).name
        step = float(ml_dtypes.finfo(dtype).eps)
        x, y = np.array([1.0, 1.0 + step, 2.0], dtype), np.full(3, 3.0, dtype)
        smooth, low, high, rest = (np.zeros(3, dtype) for _ in range(4))
        halves(x, y, smooth, low, high, rest)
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


def _check_emulated(device: krn.host.Device) -> None:
    with device:
        x, out = np.ones(2, np.float16), np.zeros(2, np.float16)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            unlisted(x, out)
        # digamma(1) is minus the Euler constant, 0.5772156649, rounded once to f16
        assert out.tolist() == [float(np.float16(-0.5772156649015329))] * 2, out
        told = [str(warning.message) for warning in caught if "form on" in str(warning.message)]
        assert told, [str(warning.message) for warning in caught]
        log.info(
            "[device %s] digamma(1) in f16 is %s, with the warning: %s", device.target.arch, float(out[0]), told[0]
        )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
