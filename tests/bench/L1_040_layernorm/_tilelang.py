"""LayerNorm over the three trailing axes of a float32 batch, eps 1e-5, with TileLang; each sample is one row. On CUDA a
short row is one block of THREADS threads that walks it in tiles as wide as the row up to BLOCK, three passes with
T.reduce_sum (mean, centered sum of squares, normalize). A long row is cut into chunks, since one block per row of
millions leaves the card idle (2 blocks at mid, 16 at kb): the first kernel sums each chunk's values and squares, both
shifted by the row's first value so the variance keeps its digits, and the second joins a row's chunk sums into its
mean and scale and normalizes its own chunk, walking the blocks backwards so its first reads hit the L2 lines the first
kernel read last; each value is read twice and written once, the scheme of this folder's Triton version, with the tile
reductions of the upstream online_softmax example (examples/online_softmax/online_softmax.py at 348e807). Metal has no
tile reductions, so there one thread per sample walks its values in 1024-element chunks in the same three passes."""

import pytest
import tilelang
import tilelang.language as T
import torch
from kbench import setup

DEVICE = "mps" if torch.backends.mps.is_available() else "cuda"
THREADS = 128
BLOCK = 4096
ROW_MAX = 8192
CHUNKS = 256
CHUNK_MIN_TILES = 4
EPS = 1e-5


@tilelang.jit
def row_tiles(rows: int, cols: int, block: int):
    @T.prim_func
    def main(a_x: T.Tensor((rows, cols), T.float32), b_y: T.Tensor((rows, cols), T.float32)):
        with T.Kernel(rows, threads=THREADS) as bx:
            x = T.alloc_fragment((1, block), T.float32)
            acc = T.alloc_fragment((1, block), T.float32)
            total = T.alloc_fragment((1,), T.float32)
            mean = T.alloc_fragment((1,), T.float32)
            rstd = T.alloc_fragment((1,), T.float32)
            T.clear(acc)
            for c in T.serial(T.ceildiv(cols, block)):
                T.copy(a_x[bx, c * block], x)
                for i, j in T.Parallel(1, block):
                    acc[i, j] += T.if_then_else(c * block + j < cols, x[i, j], 0.0)
            T.reduce_sum(acc, total, dim=1)
            for i in T.Parallel(1):
                mean[i] = total[i] / cols
            T.clear(acc)
            for c in T.serial(T.ceildiv(cols, block)):
                T.copy(a_x[bx, c * block], x)
                for i, j in T.Parallel(1, block):
                    d = T.if_then_else(c * block + j < cols, x[i, j] - mean[i], 0.0)
                    acc[i, j] += d * d
            T.reduce_sum(acc, total, dim=1)
            for i in T.Parallel(1):
                rstd[i] = 1.0 / T.sqrt(total[i] / cols + EPS)
            for c in T.serial(T.ceildiv(cols, block)):
                T.copy(a_x[bx, c * block], x)
                for i, j in T.Parallel(1, block):
                    x[i, j] = (x[i, j] - mean[i]) * rstd[i]
                T.copy(x, b_y[bx, c * block])

    return main


@tilelang.jit
def chunk_sums(rows: int, cols: int, chunks: int, span: int):
    @T.prim_func
    def main(a_x: T.Tensor((rows, cols), T.float32), parts: T.Tensor((rows, 2, chunks), T.float32)):
        with T.Kernel(chunks, rows, threads=THREADS) as (chunk, row):
            x = T.alloc_fragment((1, BLOCK), T.float32)
            acc = T.alloc_fragment((1, BLOCK), T.float32)
            acc_squares = T.alloc_fragment((1, BLOCK), T.float32)
            total = T.alloc_fragment((1,), T.float32)
            squares = T.alloc_fragment((1,), T.float32)
            T.clear(acc)
            T.clear(acc_squares)
            for k in T.serial(span):
                start = (chunk * span + k) * BLOCK
                T.copy(a_x[row, start], x)
                for i, j in T.Parallel(1, BLOCK):
                    d = T.if_then_else(start + j < cols, x[i, j] - a_x[row, 0], 0.0)
                    acc[i, j] += d
                    acc_squares[i, j] += d * d
            T.reduce_sum(acc, total, dim=1)
            T.reduce_sum(acc_squares, squares, dim=1)
            parts[row, 0, chunk] = total[0]
            parts[row, 1, chunk] = squares[0]

    return main


@tilelang.jit
def chunk_normalize(rows: int, cols: int, chunks: int, span: int, width: int):
    @T.prim_func
    def main(
        a_x: T.Tensor((rows, cols), T.float32),
        parts: T.Tensor((rows, 2, chunks), T.float32),
        b_y: T.Tensor((rows, cols), T.float32),
    ):
        with T.Kernel(chunks, rows, threads=THREADS) as (bx, by):
            row = rows - 1 - by
            chunk = chunks - 1 - bx
            sums = T.alloc_fragment((1, width), T.float32)
            squares = T.alloc_fragment((1, width), T.float32)
            total = T.alloc_fragment((1,), T.float32)
            square = T.alloc_fragment((1,), T.float32)
            mean = T.alloc_fragment((1,), T.float32)
            rstd = T.alloc_fragment((1,), T.float32)
            x = T.alloc_fragment((1, BLOCK), T.float32)
            for i, j in T.Parallel(1, width):
                sums[i, j] = T.if_then_else(j < chunks, parts[row, 0, j], 0.0)
                squares[i, j] = T.if_then_else(j < chunks, parts[row, 1, j], 0.0)
            T.reduce_sum(sums, total, dim=1)
            T.reduce_sum(squares, square, dim=1)
            for i in T.Parallel(1):
                shifted = total[i] / cols
                mean[i] = a_x[row, 0] + shifted
                rstd[i] = 1.0 / T.sqrt(square[i] / cols - shifted * shifted + EPS)
            for k in T.serial(span):
                start = (chunk * span + k) * BLOCK
                T.copy(a_x[row, start], x)
                for i, j in T.Parallel(1, BLOCK):
                    x[i, j] = (x[i, j] - mean[i]) * rstd[i]
                T.copy(x, b_y[row, start])

    return main


@tilelang.jit
def layer_norm_columns(a_x, b_y, batch: int, n: int, chunk: int = 1024):
    a_x: T.Tensor((batch, n), T.float32)
    b_y: T.Tensor((batch, n), T.float32)
    with T.Kernel(batch, threads=1) as bx:
        part = T.alloc_fragment((1,), T.float32)
        total = T.alloc_fragment((1,), T.float32)
        mean = T.alloc_fragment((1,), T.float32)
        rstd = T.alloc_fragment((1,), T.float32)
        total[0] = 0.0
        for c in T.serial(T.ceildiv(n, chunk)):
            part[0] = 0.0
            for j in T.serial(T.min(chunk, n - c * chunk)):
                part[0] = part[0] + a_x[bx, c * chunk + j]
            total[0] = total[0] + part[0]
        mean[0] = total[0] / n
        total[0] = 0.0
        for c in T.serial(T.ceildiv(n, chunk)):
            part[0] = 0.0
            for j in T.serial(T.min(chunk, n - c * chunk)):
                d = a_x[bx, c * chunk + j] - mean[0]
                part[0] = part[0] + d * d
            total[0] = total[0] + part[0]
        rstd[0] = 1.0 / T.sqrt(total[0] / n + 1e-5)
        for c in T.serial(T.ceildiv(n, chunk)):
            for j in T.serial(T.min(chunk, n - c * chunk)):
                b_y[bx, c * chunk + j] = (a_x[bx, c * chunk + j] - mean[0]) * rstd[0]


def layer_norm(x: torch.Tensor) -> torch.Tensor:
    flat = x.reshape(x.shape[0], -1)
    rows, cols = flat.shape
    out = torch.empty_like(flat)
    if DEVICE == "mps":
        layer_norm_columns(flat, out, batch=rows, n=cols)
        torch.mps.synchronize()
    elif cols <= ROW_MAX:
        row_tiles(rows, cols, min(BLOCK, 1 << (cols - 1).bit_length()))(flat, out)
    else:
        tiles = -(-cols // BLOCK)
        chunks = min(CHUNKS, -(-tiles // CHUNK_MIN_TILES))
        span = -(-tiles // chunks)
        parts = torch.empty((rows, 2, chunks), dtype=torch.float32, device=x.device)
        chunk_sums(rows, cols, chunks, span)(flat, parts)
        chunk_normalize(rows, cols, chunks, span, 1 << (chunks - 1).bit_length())(flat, parts, out)
    return out.view(x.shape)


@setup
def check(data, bench):
    if not (torch.backends.mps.is_available() or torch.cuda.is_available()):
        pytest.skip("unsupported: tilelang needs an MPS or CUDA device here")
    (x,) = data.inputs
    data.check(bench(layer_norm)(torch.as_tensor(x, device=DEVICE)).cpu().numpy())
