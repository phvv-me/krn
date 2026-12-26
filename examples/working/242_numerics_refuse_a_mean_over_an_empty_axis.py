"""
A mean over an axis the host shape proves empty raises ZeroDivisionError before the launch, and leaves the output
untouched

An empty reduction is the one case the host knows without running the device: the input has zero columns, so the mean
of each row has no value. The launch refuses it by name and the output keeps the -7 it was filled with. A mean over
eleven columns in the same kernel is unchanged, and a launch with no logical row, zero rows of zero columns, has nothing
to evaluate and raises nothing. A row that is empty only at run time is a different case, handled by the device raise of
#num-zero-dynamic, and is not shown here.

Milestone: 2
Topics: empty means, zero division, launch-time refusals, untouched outputs
Needs: 210_numerics_sum_rows_with_explicit_accumulators
"""

import logging

import numpy as np

import krn
from krn import block, kernel, testing, zeros
from krn import types as T

log = logging.getLogger("242_numerics_refuse_a_mean_over_an_empty_axis")


@kernel
def row_mean(x: T.mf32, out: T.mf32) -> None:
    rows, cols = block.tile(1, 16)
    total = zeros(T.f32, 1, 1)
    total += x[rows, cols].mean(axis=1, keepdims=True)
    out[rows, slice(0, 1)] = total


@testing.on_each_device
def main(device: krn.host.Device) -> None:
    with device:
        level = f"[device {device.target.arch}]"
        out = np.full((5, 1), -7.0, np.float32)
        with testing.refuses(ZeroDivisionError, "mean over an empty axis"):
            row_mean(np.zeros((5, 0), np.float32), out)
        assert (out == -7.0).all(), "the refused mean wrote its output"
        values = np.arange(55, dtype=np.float32).reshape(5, 11)
        means = np.zeros((5, 1), np.float32)
        row_mean(values, means)
        np.testing.assert_allclose(means, values.mean(axis=1, keepdims=True), rtol=1e-6)
        log.info("%s a mean over eleven columns is unchanged: %s", level, means.ravel().tolist())
        row_mean(np.zeros((0, 7), np.float32), np.zeros((0, 1), np.float32))
        log.info("%s zero rows of seven columns have no logical row and raise nothing", level)


if __name__ == "__main__":
    main()
