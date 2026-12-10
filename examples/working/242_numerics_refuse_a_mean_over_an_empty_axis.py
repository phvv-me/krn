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
from collections.abc import Callable

import numpy as np

import krn
from krn import block, kernel, zeros
from krn import types as T

log = logging.getLogger("242_numerics_refuse_a_mean_over_an_empty_axis")


@kernel
def row_mean(x, out) -> None:
    rows, cols = block.tile(1, 16)
    total = zeros(T.f32, 1, 1)
    total += x[rows, cols].mean(axis=1, keepdims=True)
    out[rows, slice(0, 1)] = total


def refused(level: str, fragment: str, launch: Callable[[], None], out: np.ndarray) -> None:
    """The launch must raise ZeroDivisionError whose message holds `fragment`, and `out` must keep its fill."""
    try:
        launch()
    except ZeroDivisionError as error:
        assert fragment in str(error), str(error)
        assert (out == -7.0).all(), "the refused mean wrote its output"
        log.info("%s refused before the launch: %s", level, str(error).split(": ", 1)[-1])
    else:
        raise AssertionError("expected ZeroDivisionError for a mean over an empty axis")


def check(device: krn.host.Device) -> None:
    with device:
        level = f"[device {device.target.arch}]"
        out = np.full((5, 1), -7.0, np.float32)
        refused(
            level,
            "mean over an empty axis",
            lambda: row_mean(np.zeros((5, 0), np.float32), out),
            out,
        )
        values = np.arange(55, dtype=np.float32).reshape(5, 11)
        means = np.zeros((5, 1), np.float32)
        row_mean(values, means)
        np.testing.assert_allclose(means, values.mean(axis=1, keepdims=True), rtol=1e-6)
        log.info("%s a mean over eleven columns is unchanged: %s", level, means.ravel().tolist())
        row_mean(np.zeros((0, 7), np.float32), np.zeros((0, 1), np.float32))
        log.info("%s zero rows of seven columns have no logical row and raise nothing", level)


def main() -> None:
    for device in krn.devices():
        check(device)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
