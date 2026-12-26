"""A masked score gets weight 0 and a row with no weights is NaN, as NumPy and PyTorch give, on every device

A softmax reads each row as it is and raises nothing. A score of -inf in a finite row weighs 0 and the others match the
float64 reference. A row with a NaN, with +inf or of only -inf has no weights and is NaN throughout, and the other rows
of the batch are untouched by it. A kernel that must refuse such a row says so itself. A batch with no rows returns an
empty array, and a mean whose output has more rows than its input leaves the extra rows as they were.

Milestone: 2
Topics: masked -inf scores, NaN rows, infinite scores, fully masked rows, ZeroDivisionError, empty batches, padded rows
Needs: 515_tiles_write_a_row_softmax
"""

import logging

import numpy as np

import krn
from krn import block, empty_like, items, kernel, math, zeros
from krn import types as T

log = logging.getLogger("246_numerics_nonfinite_rows_on_every_device")

SCORES = np.array(
    [[0, -np.inf, 1, 2], [0, np.nan, 1, 2], [np.inf, 0, np.inf, 1], [-np.inf] * 4, [3, 1, 0, 2]], np.float32
)


@kernel
def softmax_rows(x: T.mf32) -> T.mf32:
    y = empty_like(x)
    rows, cols = block.tile(1, 4)
    y[rows, cols] = x[rows, cols].softmax(axis=1)
    return y


@kernel
def checked_softmax_rows(x: T.mf32, out: T.mf32) -> None:
    for row in items(len(x)):
        if math.isinf(x[row, :].max()):
            raise ZeroDivisionError("a row with no finite largest score")
        out[row, :] = x[row, :].softmax()


@kernel
def row_mean(x: T.mf32, out: T.mf32) -> None:
    rows, cols = block.tile(1, 16)
    total = zeros(T.f32, 1, 1)
    total += x[rows, cols].mean(axis=1, keepdims=True)
    out[rows, slice(0, 1)] = total


def checked_weights() -> np.ndarray:
    """The weights of the kernel that refuses a row with none. Reading them raises what the kernel raised."""
    out = krn.tensor(np.zeros_like(SCORES))
    checked_softmax_rows(krn.tensor(SCORES), out)
    return out.numpy()


def main() -> None:
    for device in krn.devices():
        with device:
            level = f"[device {device.target.arch}]"
            with np.errstate(invalid="ignore"):
                exact = np.exp(SCORES.astype(np.float64) - SCORES.max(axis=1, keepdims=True))
            weights = softmax_rows(krn.tensor(SCORES)).numpy()
            np.testing.assert_allclose(weights, exact / exact.sum(axis=1, keepdims=True), rtol=2**-18)
            assert weights[0, 1] == 0.0
            lost = np.flatnonzero(np.isnan(weights).all(axis=1)).tolist()
            log.info("%s a masked score weighs %s, and rows %s have no weights", level, weights[0, 1], lost)

            try:
                checked_weights()
            except* ZeroDivisionError as errors:
                log.info("%s a kernel that must refuse such a row does: %s", level, errors.exceptions[0])
            else:
                raise AssertionError("a row of only -inf was accepted")

            empty = softmax_rows(krn.tensor(np.zeros((0, 4), np.float32))).numpy()
            assert empty.shape == (0, 4), empty.shape
            log.info("%s a batch with no rows returns shape %s", level, empty.shape)

            out = krn.tensor(np.full((9, 1), -7.0, np.float32))
            row_mean(krn.tensor(np.ones((5, 16), np.float32)), out)
            np.testing.assert_array_equal(out.numpy().ravel(), np.array([1.0] * 5 + [-7.0] * 4, np.float32))
            log.info("%s output rows past the input keep their value: %s", level, out.numpy().ravel().tolist())


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
