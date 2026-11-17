"""Transpose views: `x.T` moves no bytes, a kernel reads it through its strides, and a write through it reaches the base

`x.T` and `x.transpose(*axes)` return a view over the same storage, so a transpose changes the shape and the strides and
copies nothing. Here a kernel reads `a.T` through its strides, checked against NumPy's `.T`, and a kernel writes through
`base.T`, after which the base holds the values, checked too. Example 555 makes the dense copy that `copy()` names, and
the transposed view stays the view it is here.

Not shown: a reversed row with a negative stride, and a writable view whose elements share bytes. Neither has a public
spelling yet (#layout-negative), so the layout validator refuses them. The copy's owner and receipts are internal too,
so the checks here are the values and the strides.

Milestone: 1
Topics: views, transposes, strides, writes through a view
Needs: 120_language_mutate_arrays_and_tiles_with_stores
"""

import logging

import numpy as np

import krn
from krn import block, kernel
from krn import types as T

log = logging.getLogger("125_language_view_a_transpose_without_copying")


@kernel
def copy_matrix(x: T.mf32, out: T.mf32) -> None:
    # The kernel reads `x` and writes `out` by index; it does not know that `x` is a view.
    rows, cols = block.tile(16, 16)
    out[rows, cols] = x[rows, cols]


def main() -> None:
    device = krn.device()
    level = f"[device {device.target.arch}]"

    a = np.arange(6, dtype=np.float32).reshape(2, 3)
    view = krn.tensor(a, device=device).T
    assert view.shape == (3, 2)
    assert view.numpy().strides == a.T.strides, view.numpy().strides
    np.testing.assert_array_equal(view.numpy(), a.T)
    read = krn.empty((3, 2), dtype=T.f32, device=device)
    copy_matrix(view, read)
    np.testing.assert_array_equal(read.numpy(), a.T)
    log.info(
        "%s a kernel reads the view of [[0, 1, 2], [3, 4, 5]] through strides %s: %s",
        level,
        view.numpy().strides,
        a.T.tolist(),
    )

    values = np.arange(6, dtype=np.float32).reshape(3, 2) * 10
    base = krn.tensor(np.zeros((2, 3), np.float32), device=device)
    copy_matrix(krn.tensor(values, device=device), base.T)
    np.testing.assert_array_equal(base.numpy(), values.T)
    log.info("%s a write through base.T lands in base: %s", level, base.numpy().tolist())


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
