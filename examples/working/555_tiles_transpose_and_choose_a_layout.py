"""Transpose into a new layout: `x.T` is a view over the same storage, and `.copy()` makes the transposed layout dense

Two kernels run over one transpose. The first reads `x.T` as a view, through its strides, and the second reads
`x.T.copy()`, a dense array in the transposed layout that the copy owns. Each doubles what it reads and stores it in a
new array, and both results are checked against NumPy's transpose of the doubled input, on a two by three input and on
a ragged 19 by 13 one. The view keeps the strides of the input reversed, and the copy has the strides of a fresh
C-ordered NumPy array.

Not shown: choosing a layout. The sketch's layout choice has no public API. `Tile.relayout` changes which lane owns each
element, not how the storage is laid out, and example 550 shows the one layout choice a kernel makes today, the row
stride of its shared tile. The choice is dropped here rather than approximated with `relayout`.

Milestone: 4
Topics: transposed views, dense copies, storage ownership, ragged tiles
Needs: 125_language_view_a_transpose_without_copying, 550_tiles_transpose_through_shared_memory
"""

import logging

import numpy as np

import krn
from krn import Matrix, block, kernel
from krn import types as T

log = logging.getLogger("555_tiles_transpose_and_choose_a_layout")


@kernel
def double_matrix(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(16, 16)
    out[rows, cols] = x[rows, cols] * 2


def main() -> None:
    device = krn.device()
    level = f"[device {device.target.arch}]"
    rng = np.random.default_rng(0)  # seed 0
    inputs = (np.arange(6, dtype=np.float32).reshape(2, 3), rng.standard_normal((19, 13)).astype(np.float32))

    for a in inputs:
        x = krn.tensor(a, device=device)
        view, dense = x.T, x.T.copy()
        through_view = krn.empty(view.shape, dtype=T.f32, device=device)
        through_copy = krn.empty(dense.shape, dtype=T.f32, device=device)
        double_matrix(view, through_view)
        double_matrix(dense, through_copy)
        np.testing.assert_array_equal(through_view.numpy(), 2 * a.T)
        np.testing.assert_array_equal(through_copy.numpy(), 2 * a.T)
        assert view.numpy().strides == a.T.strides, view.numpy().strides
        assert dense.numpy().strides == np.ascontiguousarray(a.T).strides, dense.numpy().strides
        log.info(
            "%s %s transpose: the view keeps strides %s, the copy is dense at %s, and both double to the NumPy result",
            level,
            a.shape,
            view.numpy().strides,
            dense.numpy().strides,
        )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
