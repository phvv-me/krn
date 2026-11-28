"""Square product C = A @ B in float32 with TileLang: one block per 32 by 32 tile of C, A and B tiles staged in shared
memory with three pipeline stages and the product accumulated in a fragment by a serial float32 multiply-add loop:
T.gemm would lower float32 to TF32 tensor cores on NVIDIA and drop mantissa bits. The lowering does not guard a partial
tile, so a ragged m, k or n is zero-padded to whole tiles on the host; aligned shapes pass through unchanged. Every tile
is float32, so the same source runs on Metal and on NVIDIA cards."""

import pytest
import tilelang
import tilelang.language as T
import torch
from kbench import setup

BLOCK = 32
DEVICE = "mps" if torch.backends.mps.is_available() else "cuda"
SYNCHRONIZE = torch.mps.synchronize if DEVICE == "mps" else torch.cuda.synchronize


@tilelang.jit
def matmul_kernel(a_a, b_b, c_c, m: int, n: int, k: int, block: int = BLOCK):
    a_a: T.Tensor((m, k), T.float32)
    b_b: T.Tensor((k, n), T.float32)
    c_c: T.Tensor((m, n), T.float32)
    with T.Kernel(T.ceildiv(n, block), T.ceildiv(m, block), threads=128) as (bx, by):
        a_s = T.alloc_shared((block, block), T.float32)
        b_s = T.alloc_shared((block, block), T.float32)
        c_l = T.alloc_fragment((block, block), T.float32)
        T.clear(c_l)
        for ko in T.Pipelined(T.ceildiv(k, block), num_stages=3):
            T.copy(a_a[by * block, ko * block], a_s)
            T.copy(b_b[ko * block, bx * block], b_s)
            for kk in T.serial(block):
                for i, j in T.Parallel(block, block):
                    c_l[i, j] = c_l[i, j] + a_s[i, kk] * b_s[kk, j]
        T.copy(c_l, c_c[by * block, bx * block])


def _tiled(x: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
    """x zero-padded to rows by cols, and x itself when it already has that shape."""
    if x.shape == (rows, cols):
        return x
    padded = torch.zeros(rows, cols, dtype=torch.float32, device=x.device)
    padded[: x.shape[0], : x.shape[1]] = x
    return padded


def matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    m, k = a.shape
    n = b.shape[1]
    pm, pk, pn = ((d + BLOCK - 1) // BLOCK * BLOCK for d in (m, k, n))
    c = torch.empty(pm, pn, dtype=torch.float32, device=a.device)
    matmul_kernel(_tiled(a, pm, pk), _tiled(b, pk, pn), c, m=pm, n=pn, k=pk)
    SYNCHRONIZE()
    return c[:m, :n]


@setup
def check(data, bench):
    if not (torch.backends.mps.is_available() or torch.cuda.is_available()):
        pytest.skip("unsupported: tilelang needs an MPS or CUDA device here")
    (a, b) = data.inputs
    data.check(bench(matmul)(torch.as_tensor(a, device=DEVICE), torch.as_tensor(b, device=DEVICE)).cpu().numpy())
