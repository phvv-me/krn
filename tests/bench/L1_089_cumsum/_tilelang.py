"""Cumulative sum along each row of a float32 batch with TileLang. On CUDA, one block of THREADS threads per row walks
it in tiles as wide as the row up to BLOCK: each tile is staged in shared memory, scanned there by T.cumsum (the tile
scan of tilelang/language/scan_op.py at 348e807), offset by the carry of the earlier tiles and written, and its last
prefix joins the carry. Metal has no tile scans, so there one thread per row walks it in order with a one-element
fragment as the running sum."""

import pytest
import tilelang
import tilelang.language as T
import torch
from kbench import setup

DEVICE = "mps" if torch.backends.mps.is_available() else "cuda"
THREADS = 256
BLOCK = 2048


@tilelang.jit
def cumsum_tiles(rows: int, cols: int, block: int):
    @T.prim_func
    def main(a_x: T.Tensor((rows, cols), T.float32), b_y: T.Tensor((rows, cols), T.float32)):
        with T.Kernel(rows, threads=THREADS) as bx:
            tile = T.alloc_shared((block,), T.float32)
            carry = T.alloc_fragment((1,), T.float32)
            T.fill(carry, 0.0)
            for c in T.serial(T.ceildiv(cols, block)):
                for j in T.Parallel(block):
                    tile[j] = T.if_then_else(c * block + j < cols, a_x[bx, c * block + j], 0.0)
                T.cumsum(tile, dim=0)
                for j in T.Parallel(block):
                    if c * block + j < cols:
                        b_y[bx, c * block + j] = tile[j] + carry[0]
                for i in T.Parallel(1):
                    carry[i] = carry[i] + tile[block - 1]

    return main


@tilelang.jit
def cumsum_columns(a_x, b_y, rows: int, cols: int):
    a_x: T.Tensor((rows, cols), T.float32)
    b_y: T.Tensor((rows, cols), T.float32)
    with T.Kernel(rows, threads=1) as bx:
        run = T.alloc_fragment((1,), T.float32)
        run[0] = 0.0
        for c in T.serial(cols):
            run[0] = run[0] + a_x[bx, c]
            b_y[bx, c] = run[0]


def cumsum_rows(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    rows, cols = x.shape
    if DEVICE == "cuda":
        cumsum_tiles(rows, cols, min(BLOCK, 1 << (cols - 1).bit_length()))(x, out)
    else:
        cumsum_columns(x, out, rows=rows, cols=cols)
        torch.mps.synchronize()
    return out


@setup
def check(data, bench):
    if not (torch.backends.mps.is_available() or torch.cuda.is_available()):
        pytest.skip("unsupported: tilelang needs an MPS or CUDA device here")
    (x,) = data.inputs
    data.check(bench(cumsum_rows)(torch.as_tensor(x, device=DEVICE)).cpu().numpy())
