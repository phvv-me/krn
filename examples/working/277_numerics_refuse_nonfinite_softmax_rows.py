"""
The softmax of a row with a NaN, an infinite score or no finite score is refused, and padding is never a row

The builtin softmax checks each logical row at its semantic boundary: a NaN score or a +inf score raises ValueError, a
row whose every score is -inf raises ZeroDivisionError, and a finite row with some -inf scores gives those entries
weight 0. A query batch with no rows returns an empty array. Padded lanes past an edge are never a row, so a mean whose
output has more rows than its input leaves the extra rows at the value they held before the launch. Not shown: the
device-side payload of a mean over an empty row (the reduced extent of a logical row that is dynamically empty), since
no kernel here can make a logical row empty at run time, and the hand-written softmax, which returns NaN silently on
this Mac instead of raising (recorded as a finding in the lane's notes, not asserted here).

Milestone: 2
Topics: softmax, nonfinite scores, masked weights, ZeroDivisionError, padded rows, empty batches
Needs: 515_tiles_write_a_row_softmax
"""

import logging

import numpy as np

import krn
from krn import block, empty_like, kernel, zeros
from krn import types as T

log = logging.getLogger("277_numerics_refuse_nonfinite_softmax_rows")


@kernel
def softmax_rows(x) -> T.mf32:
    y = empty_like(x)
    rows, cols = block.tile(1, 8)
    y[rows, cols] = x[rows, cols].softmax(axis=1)
    return y


@kernel
def row_mean(x, out) -> None:
    rows, cols = block.tile(1, 16)
    total = zeros(T.f32, 1, 1)
    total += x[rows, cols].mean(axis=1, keepdims=True)
    out[rows, slice(0, 1)] = total


def refused(device: krn.host.Device, scores: list[float], error: type[Exception], fragment: str) -> str:
    with device:
        try:
            softmax_rows(krn.tensor(np.array([scores], np.float32)))
        except error as caught:
            assert fragment in str(caught), str(caught)
            return str(caught)
        raise AssertionError(f"expected {error.__name__} naming {fragment!r}")


def main() -> None:
    for device in krn.devices():
        with device:
            level = f"[device {device.target.arch}]"
            masked = softmax_rows(krn.tensor(np.array([[0, -np.inf, 1]], np.float32))).numpy()
            exact = np.exp([0.0, 1.0]) / np.exp([0.0, 1.0]).sum()
            np.testing.assert_allclose(masked[0], [exact[0], 0.0, exact[1]], rtol=2**-22)
            log.info("%s a finite row with a -inf score gives that score weight %s", level, masked[0, 1])

            message = refused(device, [np.nan, 0, 1], ValueError, "NaN")
            log.info("%s a NaN score is refused: %s", level, message)
            message = refused(device, [np.inf, 0, 1], ValueError, "+inf")
            log.info("%s a +inf score is refused: %s", level, message)
            message = refused(device, [-np.inf] * 3, ZeroDivisionError, "-inf")
            log.info("%s a row of only -inf scores is refused: %s", level, message)

            empty = softmax_rows(krn.tensor(np.zeros((0, 8), np.float32))).numpy()
            assert empty.shape == (0, 8), empty.shape
            log.info("%s an empty query batch returns an empty array of shape %s", level, empty.shape)

            out = krn.tensor(np.full((9, 1), -7.0, np.float32))
            row_mean(krn.tensor(np.ones((5, 16), np.float32)), out)
            np.testing.assert_array_equal(out.numpy().ravel(), np.array([1.0] * 5 + [-7.0] * 4, np.float32))
            log.info("%s output rows past the input keep their value: %s", level, out.numpy().ravel().tolist())


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
