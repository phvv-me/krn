"""KernelBench level 1, the products of a matrix in krn as written kernels. The product of two matrices is a tiled
GEMM: 128 by 128 output tiles that walk K in steps of 16 into a float32 accumulator, leading axes of A flattened
into rows. A batch of products and a kept triangle sum each output element on a thread; a vector is a row a block,
its lanes striding the row and meeting in a block reduction; a diagonal and a scalar scale each element."""

from kbench import setup

import krn
from krn import Blocks, Matrix, T, Tensor, Tiles, Vector, block, cg, items, kernel, pipelined, zeros

TILE = 128
LANES = 512
TRIANGLES = {"upper": 1, "lower": -1}


@kernel
def matmul(a: Matrix[T.f32], b: Matrix[T.f32], out: Matrix[T.f32]):
    rows, cols = block.tile(TILE, TILE)
    acc = zeros(TILE, TILE)
    for ks in pipelined(a.shape[1], 16):
        acc += a[rows, ks] @ b[ks, cols]
    out[rows, cols] = acc


@kernel
def batched(a: Tensor[T.f32, T.L[3]], b: Tensor[T.f32, T.L[3]], out: Tensor[T.f32, T.L[3]]) -> None:
    for p, r, c in items(out.shape[0], out.shape[1], out.shape[2]):
        total = 0.0
        for k in range(a.shape[2]):
            total += a[p, r, k] * b[p, k, c]
        out[p, r, c] = total


@kernel
def triangle(a: Matrix[T.f32], b: Matrix[T.f32], out: Matrix[T.f32], side: T.i64) -> None:
    """The entries of a @ b on the diagonal and on its `side`, 1 above and -1 below; the others are zero."""
    for r, c in items(out.shape[0], out.shape[1]):
        total = 0.0
        if (c - r) * side >= 0:
            for k in range(a.shape[1]):
                total += a[r, k] * b[k, c]
        out[r, c] = total


@kernel
def matvec(a: Matrix[T.f32], x: Vector[T.f32], y: Matrix[T.f32], lanes: int) -> None:
    r, lane = block.index().x, block.thread_rank()
    total = 0.0
    for k in range(lane, a.shape[1], lanes):
        total += a[r, k] * x[k]
    total = cg.this_thread_block().reduce(total, cg.plus)
    if lane == 0:
        y[r, 0] = total


@kernel
def rows_scaled(a: Vector[T.f32], b: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    for r, c in items(out.shape[0], out.shape[1]):
        out[r, c] = a[r] * b[r, c]


@kernel
def scaled(a: Matrix[T.f32], out: Matrix[T.f32], scale: T.f32) -> None:
    for r, c in items(a.shape[0], a.shape[1]):
        out[r, c] = a[r, c] * scale


@setup
def check(data, bench, device):
    a, *rest = data.inputs
    params = data.params
    if not rest:
        out = krn.empty(a.shape, dtype=T.f32, device=device)
        bench(scaled)(krn.tensor(a, device=device), out, params["scalar"])
        data.check(out.numpy())
        return
    (b,) = rest
    held = krn.tensor(b, device=device)
    if params.get("diagonal"):
        out = krn.empty(b.shape, dtype=T.f32, device=device)
        bench(rows_scaled)(krn.tensor(a, device=device), held, out)
    elif b.ndim == 1:
        out = krn.empty((a.shape[0], 1), dtype=T.f32, device=device)
        bench(matvec)(krn.tensor(a, device=device), held, out, LANES, launch=Blocks(a.shape[0], threads=LANES))
    elif b.ndim == 3:
        out = krn.empty((*a.shape[:2], b.shape[2]), dtype=T.f32, device=device)
        bench(batched)(krn.tensor(a, device=device), held, out)
    elif side := TRIANGLES.get(params.get("triangle", "")):
        out = krn.empty((a.shape[0], b.shape[1]), dtype=T.f32, device=device)
        bench(triangle)(krn.tensor(a, device=device), held, out, side)
    else:
        flat = krn.tensor(a.reshape(-1, a.shape[-1]), device=device)
        out = krn.empty((flat.shape[0], b.shape[1]), dtype=T.f32, device=device)
        bench(matmul)(flat, held, out, launch=Tiles(out.shape, (TILE, TILE)))
    data.check(out.numpy().reshape(*a.shape[: a.ndim - 1], -1) if b.ndim == 2 and not params else out.numpy())
