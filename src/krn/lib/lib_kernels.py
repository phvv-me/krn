from .. import (
    Matrix,
    T,
    Tensor,
    Vector,
    block,
    items,
    kernel,
    pipelined,
    zeros,
)
from .tiles import coordinates

PRODUCT_TILE = 16


@kernel
def batched_matmul[E: T.fp, D: T.fp](
    a: Tensor[E, T.L[3]], b: Tensor[E, T.L[3]], out: Tensor[D, T.L[3]], first: T.i64
) -> None:
    row_tiles = (a.shape[1] + PRODUCT_TILE - 1) // PRODUCT_TILE
    col_tiles = (b.shape[2] + PRODUCT_TILE - 1) // PRODUCT_TILE
    tx, ty, batch = coordinates(first, col_tiles, row_tiles)
    row, col = ty * PRODUCT_TILE, tx * PRODUCT_TILE
    acc = zeros(PRODUCT_TILE, PRODUCT_TILE)
    for ks in pipelined(a.shape[2], PRODUCT_TILE):
        acc += a[batch, row : row + PRODUCT_TILE, ks] @ b[batch, ks, col : col + PRODUCT_TILE]
    out[batch, row : row + PRODUCT_TILE, col : col + PRODUCT_TILE] = acc.to(out.dtype)


@kernel
def matmul_epilogue[E: T.fp, D: T.fp](
    a: Matrix[E],
    b: Matrix[E],
    bias: Vector[D],
    out: Matrix[D],
    biased=False,
    relu=False,
    gelu=False,
    silu=False,
    bm=16,
    bn=16,
    bk=8,
) -> None:
    """`out = activation(a @ b + bias)`, the operands multiplied as stored and the result in `out`'s type.

    `bias` is read only when `biased` is set, so any vector will do otherwise."""
    rows, cols = block.tile(bm, bn)
    acc = zeros(bm, bn)
    for ks in pipelined(a.shape[1], bk):
        acc += a[rows, ks] @ b[ks, cols]
    if biased:
        acc += bias[cols]
    if relu:
        acc = acc.relu()
    if gelu:
        acc = acc.gelu()
    if silu:
        acc = acc.silu()
    out[rows, cols] = acc


@kernel
def widened(x, y) -> None:
    """`y = x`, each element converted to the element type of `y`."""
    for r, c in items(x.shape[0], x.shape[1]):
        y[r, c] = x[r, c].to(y.dtype)
