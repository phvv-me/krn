from ... import (
    Matrix,
    T,
    Tensor,
    block,
    items,
    kernel,
    pipelined,
    zeros,
)
from ..tiles import coordinates

PRODUCT_TILE = 16


@kernel
def batched_matmul[E: T.fp, D: T.fp](
    a: Tensor[E, T.L[3]],
    b: Tensor[E, T.L[3]],
    out: Tensor[D, T.L[3]],
    first: T.i64,
    alpha: T.f32,
    beta: T.f32,
    high=PRODUCT_TILE,
    wide=PRODUCT_TILE,
    step=PRODUCT_TILE,
    scaled=False,
    added=False,
) -> None:
    """One `high` by `wide` tile of a product a block, `step` of the depth a product.

    `scaled` multiplies it by `alpha`, and `added` adds `beta` times what `out` holds."""
    row_tiles = (a.shape[1] + high - 1) // high
    col_tiles = (b.shape[2] + wide - 1) // wide
    tx, ty, batch = coordinates(first, col_tiles, row_tiles)
    row, col = ty * high, tx * wide
    acc = zeros(high, wide)
    for ks in pipelined(a.shape[2], step):
        acc += a[batch, row : row + high, ks] @ b[batch, ks, col : col + wide]
    if scaled:
        acc = acc * alpha
    if added:
        acc += out[batch, row : row + high, col : col + wide] * beta
    out[batch, row : row + high, col : col + wide] = acc


@kernel
def matmul_tiles[E: T.fp, D: T.fp](a: Matrix[E], b: Matrix[E], out: Matrix[D], bm=16, bn=16, bk=8) -> None:
    """`out = a @ b`, a tile a block, the operands multiplied as stored and the result in `out`'s type."""
    rows, cols = block.tile(bm, bn)
    acc = zeros(bm, bn)
    for ks in pipelined(a.shape[1], bk):
        acc += a[rows, ks] @ b[ks, cols]
    out[rows, cols] = acc


@kernel
def runs_added[E: T.fp, D: T.fp](runs: Tensor[E, T.L[3]], out: Matrix[D]) -> None:
    """The sum of the products of the runs of a depth, one in each plane of `runs`."""
    for r, c in items(out):
        out[r, c] = runs[:, r, c].sum()


@kernel
def widened[E: T.fp, D: T.fp](x: Matrix[E], y: Matrix[D]) -> None:
    """`y = x`, each element converted to the element type of `y`."""
    for r, c in items(x):
        y[r, c] = x[r, c]
