"""KernelBench level 1, problem 6 in krn, the written-kernel route: the tiled GEMM of problem 1, walking the long K axis
in steps of 16 into a float32 accumulator. Each output tile is one block, so the K loop is the whole cost."""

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
    a, b = (krn.tensor(x, device=device) for x in data.inputs)
    out = krn.empty((a.shape[0], b.shape[1]), dtype=T.f32, device=device)
    bench(matmul)(a, b, out, launch=Tiles(out.shape, (TILE, TILE)))
    data.check(out.numpy())
