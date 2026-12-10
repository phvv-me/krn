"""A finite row with masked -inf scores normalizes with weight 0 on the masked entries, while NaN, infinite and fully
masked rows are refused, on every device

A row with some -inf scores and a finite maximum is valid: the masked entries get weight 0 and the others match the
float64 reference. A row holding a NaN, one or several +inf scores, or only -inf scores is refused before any write, by
ValueError for the first two and ZeroDivisionError for the last, and the message names the score. A batch with no rows
returns an empty array. Each check runs on every device the session lists.

Milestone: 2
Topics: masked -inf scores, NaN and infinite refusals, several positive infinities, fully masked rows, empty batches
Needs: 277_numerics_refuse_nonfinite_softmax_rows
"""

import logging
from collections.abc import Callable

import numpy as np

import krn
from krn import block, empty_like, kernel
from krn import types as T

log = logging.getLogger("246_numerics_nonfinite_rows_on_every_device")

INF = float("inf")


@kernel
def softmax_rows(x) -> T.mf32:
    y = empty_like(x)
    rows, cols = block.tile(1, 8)
    y[rows, cols] = x[rows, cols].softmax(axis=1)
    return y


def reference(row: list[float]) -> np.ndarray:
    v = np.array(row, np.float64)
    e = np.exp(v - v.max())
    return e / e.sum()


def refused(level: str, name: str, error: type[Exception], fragment: str, launch: Callable[[], object]) -> None:
    try:
        launch()
    except error as caught:
        assert fragment in str(caught), str(caught)
        log.info("%s %s refused: %s", level, name, str(caught).splitlines()[0].split(": error: ")[-1][:110])
    else:
        raise AssertionError(f"expected {error.__name__} for {name}")


def main() -> None:
    for device in krn.devices():
        check(device)


def check(device: krn.host.Device) -> None:
    with device:
        level = f"[device {device.target.arch}]"

        row = [0.0, -INF, 1.0, 2.0, 0.5, -INF, 0.0, 1.5]  # a finite maximum with masked entries: valid
        weights = softmax_rows(krn.tensor(np.array([row], np.float32))).numpy()[0]
        assert weights[1] == 0.0 and weights[5] == 0.0, weights
        keep = [index for index, value in enumerate(row) if value != -INF]
        np.testing.assert_allclose(weights[keep], reference([row[i] for i in keep]).astype(np.float32), rtol=2**-20)
        log.info("%s masked -inf scores get weight 0 and the others match the reference", level)

        refused(
            level,
            "a NaN score",
            ValueError,
            "NaN",
            lambda: softmax_rows(krn.tensor(np.array([[np.nan, 0, 1, 2, 0, 0, 0, 0]], np.float32), device=device)),
        )
        refused(
            level,
            "a +inf score",
            ValueError,
            "+inf",
            lambda: softmax_rows(krn.tensor(np.array([[INF, 0, 1, 2, 0, 0, 0, 0]], np.float32), device=device)),
        )
        refused(
            level,
            "several +inf scores",
            ValueError,
            "+inf",
            lambda: softmax_rows(krn.tensor(np.array([[INF, INF, 1, 2, 0, 0, 0, 0]], np.float32), device=device)),
        )
        refused(
            level,
            "a row of only -inf scores",
            ZeroDivisionError,
            "-inf",
            lambda: softmax_rows(krn.tensor(np.full((1, 8), -INF, np.float32), device=device)),
        )

        empty = softmax_rows(krn.tensor(np.zeros((0, 8), np.float32))).numpy()
        assert empty.shape == (0, 8), empty.shape
        log.info("%s a batch with no rows returns shape %s", level, empty.shape)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
