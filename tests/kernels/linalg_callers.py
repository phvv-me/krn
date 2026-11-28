from krn import Const, Matrix, block, kernel
from krn import types as T
from krn.la import tril_half_diagonal


@kernel
def halve_lower(a: Matrix[T.f32], out: Matrix[T.f32], height: Const[int], width: Const[int]) -> None:
    rows, cols = block.tile(height, width)
    out[rows, cols] = tril_half_diagonal(a[rows, cols])
