from .. import (
    Const,
    Matrix,
    T,
    Vector,
    block,
    items,
    kernel,
    pipelined,
    struct,
    zeros,
)


@struct
class MatmulTiling:
    bm: Const[int] = 16
    bn: Const[int] = 16
    bk: Const[int] = 8
    bias: Const[bool] = False
    relu: Const[bool] = False
    gelu: Const[bool] = False
    silu: Const[bool] = False


@kernel
def matmul_epilogue[F: T.fp](t: MatmulTiling, a: Matrix[F], b: Matrix[F], bias: Vector[F], out: Matrix[F]) -> None:
    """`out = activation(a @ b + bias)`; `bias` is read only when `t.bias` is set, so any vector will do otherwise."""
    rows, cols = block.tile(t.bm, t.bn)
    acc = zeros(t.bm, t.bn)
    for ks in pipelined(a.shape[1], t.bk):
        acc += a[rows, ks] @ b[ks, cols]
    if t.bias:
        acc += bias[cols]
    if t.relu:
        acc = acc.relu()
    if t.gelu:
        acc = acc.gelu()
    if t.silu:
        acc = acc.silu()
    out[rows, cols] = acc


@kernel
def widened(x, y) -> None:
    """`y = x`, each element converted to the element type of `y`."""
    for r, c in items(x.shape[0], x.shape[1]):
        y[r, c] = x[r, c].to(y.dtype)
