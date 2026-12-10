"""
`Acc=` and `D=` on a sum and a mean choose the accumulator and the result, an integer sum keeps its own type, and an f64
operand must name its accumulator

On a row of [2**24, 1] the default f32 accumulator absorbs the 1, so the sum is 2**24; with `Acc=T.f64` the sum is 2**24
+ 1 and the `D=` keyword sets the returned dtype separately. A mean takes the same keywords: a mean with `Acc=T.f64` and
`D=T.f32` returns f32 of the exact mean. An integer tile sums in its own type with no conversion, and `Acc=T.i64` widens
it to i64. A float64 operand is refused by name, since its accumulator has to be chosen by the caller: a CaptureError on
a target with 64-bit floats, and on Apple GPUs, which have none, a TargetError naming f64 at launch. Not shown: `norm`
and `logsumexp`, whose keyword spelling this example does not call.

Milestone: 2
Topics: accumulators, result dtype, integer reductions, keyword refusals
Needs: 210_numerics_sum_rows_with_explicit_accumulators
"""

import logging
from collections.abc import Callable

import numpy as np

import krn
from krn import block, kernel, zeros
from krn import types as T
from krn.errors import CaptureError, TargetError

log = logging.getLogger("252_numerics_accumulator_keywords_on_sums_means_and_integers")


@kernel
def sum_default(x, out) -> None:
    rows, cols = block.tile(1, 2)
    total = zeros(T.f32, 1, 1)
    total += x[rows, cols].sum(axis=1, keepdims=True)
    out[rows, slice(0, 1)] = total


@kernel
def sum_wide(x, out) -> None:
    rows, cols = block.tile(1, 2)
    total = zeros(T.f64, 1, 1)
    total += x[rows, cols].sum(axis=1, keepdims=True, Acc=T.f64, D=T.f64)
    out[rows, slice(0, 1)] = total


@kernel
def mean_wide_accumulator(x, out) -> None:
    rows, cols = block.tile(1, 2)
    total = zeros(T.f32, 1, 1)
    total += x[rows, cols].mean(axis=1, keepdims=True, Acc=T.f64, D=T.f32)
    out[rows, slice(0, 1)] = total


@kernel
def integer_sum(x, out) -> None:
    out[0] = x.sum()


@kernel
def integer_row_sum_wide(x, out) -> None:
    rows, cols = block.tile(1, 4)
    total = zeros(T.i64, 1, 1)
    total += x[rows, cols].sum(axis=1, keepdims=True, Acc=T.i64, D=T.i64)
    out[rows, slice(0, 1)] = total


@kernel
def float64_default_sum(x: T.vf64, out: T.vf64) -> None:
    out[0] = x.sum()


@kernel
def integer_mean(x, out) -> None:
    out[0] = x.mean()


def refused(level: str, error: type[Exception], fragment: str, launch: Callable[[], None]) -> None:
    """The launch must raise `error` whose message holds `fragment`."""
    try:
        launch()
    except error as caught:
        assert fragment in str(caught), str(caught)
        log.info("%s refused by %s: %s", level, error.__name__, fragment)
    else:
        raise AssertionError(f"expected {error.__name__} containing {fragment!r}")


def main() -> None:
    for device in krn.devices():
        check(device)


def check(device: krn.host.Device) -> None:
    with device:
        level = f"[device {device.target.arch}]"
        row = np.array([[2.0**24, 1.0]], np.float32)
        default = np.zeros((1, 1), np.float32)
        sum_default(row, default)
        assert default[0, 0] == np.float32(2.0**24), default
        log.info("%s default f32 sum %s", level, default[0, 0])

        ints = np.array([1, 2, 3], np.int32)
        total = np.zeros(1, np.int32)
        integer_sum(ints, total)
        assert total[0] == 6
        widened = np.zeros((1, 1), np.int64)
        integer_row_sum_wide(ints.reshape(1, 3), widened)
        assert widened[0, 0] == 6 and widened.dtype == np.int64
        log.info("%s an i32 sum is %s, and Acc=T.i64 returns %s as i64", level, total[0], widened[0, 0])

        refused(
            level,
            CaptureError,
            "takes floats, got i32",
            lambda: integer_mean(ints, np.zeros(1, np.float32)),
        )
        if device.target.arch == "apple_m4":
            refused(
                level,
                TargetError,
                "f64 is not available on apple_m4",
                lambda: sum_wide(row, np.zeros((1, 1), np.float64)),
            )
            return
        wide = np.zeros((1, 1), np.float64)
        sum_wide(row, wide)
        assert wide[0, 0] == 2.0**24 + 1.0, wide
        mean = np.zeros((1, 1), np.float32)
        mean_wide_accumulator(row, mean)
        assert mean.dtype == np.float32 and mean[0, 0] == np.float32((2.0**24 + 1.0) / 2.0), mean
        log.info("%s Acc=f64 sum %s; mean with Acc=f64 and D=f32 %s", level, wide[0, 0], mean[0, 0])


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
