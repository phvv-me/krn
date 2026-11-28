"""KernelBench level 1, problem 11 in krn, the written-kernel route: the contraction is over the last axis of A, so its
leading axes are a view of one matrix of b * i * j rows, and the tiled GEMM of problem 1 runs once on that view.
"""

import numpy as np
from kbench import setup

import krn
from krn import Matrix, T, Tiles, block, kernel, pipelined, zeros

TILE = 128


@kernel
def matmul(a: Matrix[T.f32], b: Matrix[T.f32], out: Matrix[T.f32]):
    rows, cols = block.tile(TILE, TILE)
    acc = zeros(TILE, TILE)
    for ks in pipelined(a.shape[1], 16):
        acc += a[rows, ks] @ b[ks, cols]
    out[rows, cols] = acc


@setup
def check(data, bench, device):
    a, b = data.inputs
    flat = krn.tensor(np.ascontiguousarray(a.reshape(-1, a.shape[3])), device=device)
    out = krn.empty((flat.shape[0], b.shape[1]), dtype=T.f32, device=device)
    bench(matmul)(flat, krn.tensor(b, device=device), out, launch=Tiles(out.shape, (TILE, TILE)))
    data.check(out.numpy().reshape(*a.shape[:3], b.shape[1]))
