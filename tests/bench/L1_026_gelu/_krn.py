"""KernelBench level 1, problem 26 in krn: the exact GELU on tiles of `TILE` a block. The
helper computes 0.5 x (1 + erf(x / sqrt 2)), the formula of torch and CuPy, in the accumulator type `acc` (f32 here),
and rounds once to the element type. The 8-bit floats take the specialization, which reads `math.gelu` from its table.
Either body is one expression of the tile's loads, so each lane moves 16 bytes of a row with one vector load and one
vector store; a tile named by an assignment would move one element at a time.
"""

from kbench import setup

import krn
from krn import Matrix, T, Tile, Tiles, block, kernel, math
from tests.bench.common.py.elementwise import check_packed

ROWS = 4
COLUMNS = 1024
TILE = (ROWS, COLUMNS)
SQRT_HALF = 0.7071067811865476
ACC = T.f32


@kernel
def exact_gelu[E: T.fp, A: T.fp](v: Tile[E], acc: type[A]) -> Tile[E]:
    return (0.5 * v.to(acc) * (1 + math.erf(v.to(acc) * SQRT_HALF))).to(v.dtype)


@exact_gelu.on
def _[F: (T.f8e3m4, T.f8e4m3fn, T.f8e4m3fnuz, T.f8e5m2, T.f8e5m2fnuz), A: T.fp](v: Tile[F], acc: type[A]) -> Tile[F]:
    """An 8-bit float reads `math.gelu` from its table of every code: the function held in the type."""
    return math.gelu(v)


@kernel
def gelu[E: T.fp, A: T.fp](x: Matrix[E], y: Matrix[E], acc: type[A]) -> None:
    rows, cols = block.tile(ROWS, COLUMNS)
    y[rows, cols] = exact_gelu(x[rows, cols], acc)


@setup
def check(data, bench, device):
    if data.encoded:
        check_packed(data, bench, device, math.gelu)
        return
    (x,) = data.inputs
    held = krn.tensor(x, device=device)
    y = krn.empty(x.shape, dtype=held.dtype, device=device)
    bench(gelu)(held, y, launch=Tiles(y.shape, TILE), acc=ACC)
    data.check(y.numpy())
