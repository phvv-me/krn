"""A tiled kernel whose tile sizes are its configuration: the `Const` fields of its first parameter, which a bracket
`TileShape(...)` sets by position and a call without it takes from the struct's defaults."""

from krn import Const, Matrix, block, kernel, struct
from krn import types as T


@struct
class Blocked:
    bm: Const[int] = 4
    bn: Const[int] = 4


@kernel
def doubled(t: Blocked, x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    rows, cols = block.tile(t.bm, t.bn)
    out[rows, cols] = x[rows, cols] * 2.0
