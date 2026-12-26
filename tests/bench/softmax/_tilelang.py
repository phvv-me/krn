"""Row softmax in float32 with TileLang. On CUDA, one block of THREADS threads per row streams it through tiles as wide
as the row up to BLOCK, carrying the online maximum and scaled sum, with each tile's maximum and exponential sum from
T.reduce_max and T.reduce_sum; a second pass writes the normalized tiles. This is the upstream online_softmax example
(examples/online_softmax/online_softmax.py at 348e807) in float32, with exp in place of its exp2 of prescaled values and
the ragged last tile masked to -inf. Metal has no tile reductions, so there one thread per row makes the same two
passes column by column."""

import pytest
import tilelang
import tilelang.language as T
import torch
from kbench import setup

DEVICE = "mps" if torch.backends.mps.is_available() else "cuda"
THREADS = 128
BLOCK = 4096


@tilelang.jit
def softmax_tiles(rows: int, cols: int, block: int):
    @T.prim_func
    def main(a_x: T.Tensor((rows, cols), T.float32), b_y: T.Tensor((rows, cols), T.float32)):
        with T.Kernel(rows, threads=THREADS) as bx:
            x = T.alloc_fragment((1, block), T.float32)
            top = T.alloc_fragment((1,), T.float32)
            part = T.alloc_fragment((1,), T.float32)
            peak = T.alloc_fragment((1,), T.float32)
            total = T.alloc_fragment((1,), T.float32)
            T.fill(peak, -T.infinity(T.float32))
            T.fill(total, 0.0)
            for c in T.serial(T.ceildiv(cols, block)):
                T.copy(a_x[bx, c * block], x)
                for i, j in T.Parallel(1, block):
                    x[i, j] = T.if_then_else(c * block + j < cols, x[i, j], -T.infinity(T.float32))
                T.reduce_max(x, top, dim=1, clear=True)
                for i in T.Parallel(1):
                    top[i] = T.max(top[i], peak[i])
                for i, j in T.Parallel(1, block):
                    x[i, j] = T.exp(x[i, j] - top[i])
                T.reduce_sum(x, part, dim=1, clear=True)
                for i in T.Parallel(1):
                    total[i] = total[i] * T.exp(peak[i] - top[i]) + part[i]
                    peak[i] = top[i]
            for c in T.serial(T.ceildiv(cols, block)):
                T.copy(a_x[bx, c * block], x)
                for i, j in T.Parallel(1, block):
                    x[i, j] = T.exp(x[i, j] - peak[i]) / total[i]
                T.copy(x, b_y[bx, c * block])

    return main


@tilelang.jit
def softmax_columns(a_x, b_y, rows: int, cols: int):
    a_x: T.Tensor((rows, cols), T.float32)
    b_y: T.Tensor((rows, cols), T.float32)
    with T.Kernel(rows, threads=1) as bx:
        peak = T.alloc_fragment((1,), T.float32)
        total = T.alloc_fragment((1,), T.float32)
        peak[0] = -3.0e38
        total[0] = 0.0
        for c in T.serial(cols):
            v = a_x[bx, c]
            new_peak = T.max(peak[0], v)
            total[0] = total[0] * T.exp(peak[0] - new_peak) + T.exp(v - new_peak)
            peak[0] = new_peak
        for c in T.serial(cols):
            b_y[bx, c] = T.exp(a_x[bx, c] - peak[0]) / total[0]


def softmax_rows(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    rows, cols = x.shape
    if DEVICE == "cuda":
        softmax_tiles(rows, cols, min(BLOCK, 1 << (cols - 1).bit_length()))(x, out)
    else:
        softmax_columns(x, out, rows=rows, cols=cols)
        torch.mps.synchronize()
    return out


@setup
def check(data, bench):
    if not (torch.backends.mps.is_available() or torch.cuda.is_available()):
        pytest.skip("unsupported: tilelang needs an MPS or CUDA device here")
    (x,) = data.inputs
    data.check(bench(softmax_rows)(torch.as_tensor(x, device=DEVICE)).cpu().numpy())
