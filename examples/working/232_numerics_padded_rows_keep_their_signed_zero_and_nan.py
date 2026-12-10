"""
A ragged row keeps its signed zero and propagates a NaN among its valid lanes, and padding never changes a maximum

A row of three lanes sits in a 16-lane tile, and the 13 lanes past its edge are invalid, so they are not counted. The
device seeds a sum from its first valid lane, so a row of three -0.0 sums to -0.0 with the sign bit set, and a row with
a NaN among its valid lanes sums to NaN, since NaN is not dropped. The maximum of a ragged row is the maximum of its
valid lanes, whatever the padding holds. The NaN payload and sign are unspecified, so the NaN is compared as a class.
Not shown: a NaN in a lane past the edge, since the array has no such lane to hold it, and the emulator's sign rule,
which needs the emulator this example does not run.

Milestone: 2
Topics: padding, signed zero, NaN, ragged rows, masked reductions
Needs: 210_numerics_sum_rows_with_explicit_accumulators
"""

import logging

import numpy as np

import krn
from krn import block, kernel, zeros
from krn import types as T

log = logging.getLogger("232_numerics_padded_rows_keep_their_signed_zero_and_nan")


@kernel
def row_sum(x, out) -> None:
    rows, cols = block.tile(1, 16)
    total = zeros(T.f32, 1, 1)
    total += x[rows, cols].sum(axis=1, keepdims=True)
    out[rows, slice(0, 1)] = total


@kernel
def row_sum_from_negative_zero(x, out) -> None:
    rows, cols = block.tile(1, 16)
    total = zeros(T.f32, 1, 1) * -1.0
    total += x[rows, cols].sum(axis=1, keepdims=True)
    out[rows, slice(0, 1)] = total


@kernel
def row_max(x, out) -> None:
    rows, cols = block.tile(1, 16)
    total = zeros(T.f32, 1, 1)
    total += x[rows, cols].max(axis=1, keepdims=True)
    out[rows, slice(0, 1)] = total


def main() -> None:
    for device in krn.devices():
        check(device)


def check(device: krn.host.Device) -> None:
    with device:
        level = f"[device {device.target.arch}]"
        negative_zeros = np.full((2, 3), -0.0, np.float32)
        sums = np.zeros((2, 1), np.float32)
        row_sum_from_negative_zero(negative_zeros, sums)
        assert np.signbit(sums).all(), f"the sum of -0.0 lanes lost its sign: {sums.ravel().tolist()}"
        log.info("%s a ragged row of three -0.0 sums to a negative zero: %s", level, sums.ravel().tolist())

        with_nan = np.array([[1.0, np.nan, 2.0], [1.0, 2.0, 3.0]], np.float32)
        row_sum(with_nan, sums)
        assert np.isnan(sums[0, 0]) and sums[1, 0] == 6.0, sums.ravel().tolist()
        log.info(
            "%s a NaN among the valid lanes gives NaN, and the next row sums to 6: %s", level, sums.ravel().tolist()
        )

        ragged = np.array([[1.0, 5.0, 2.0], [-4.0, -9.0, -1.0]], np.float32)
        maxima = np.zeros((2, 1), np.float32)
        row_max(ragged, maxima)
        np.testing.assert_array_equal(maxima.ravel(), np.array([5.0, -1.0], np.float32))
        log.info("%s the maximum of a ragged row ignores the padding: %s", level, maxima.ravel().tolist())


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
