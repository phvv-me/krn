"""The `tril_half_diagonal` callers of tests/integration/test_linalg_tril.py, each one kernel over a single block that
holds the whole tile, so the tile is the matrix and the launch is one block."""

from krn import Const, Matrix, block, kernel
from krn import types as T
from krn.linalg import tril_half_diagonal


@kernel
def halve_lower(a: Matrix[T.f32], out: Matrix[T.f32], height: Const[int], width: Const[int]) -> None:
    rows, cols = block.tile(height, width)
    out[rows, cols] = tril_half_diagonal(a[rows, cols])
