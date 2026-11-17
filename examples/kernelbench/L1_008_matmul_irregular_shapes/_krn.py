"""KernelBench level 1, problem 8 in krn, the written-kernel route: the tiled GEMM of problem 1 on shapes that no tile
or K step divides, so the launch's edge tiles and the K tail step carry part of every output."""

from kbench import setup

import krn
from krn import Matrix, T, Tiles, block, kernel, pipelined, zeros


@kernel
def matmul(a: Matrix[T.f32], b: Matrix[T.f32], out: Matrix[T.f32]):
    rows, cols = block.tile(128, 128)
    acc = zeros(T.f32, 128, 128)
    for ks in pipelined(a.shape[1], 16):
        acc += a[rows, ks] @ b[ks, cols]
    out[rows, cols] = acc


@setup
def check(data, bench, device):
    a, b = (krn.tensor(x, device=device) for x in data.inputs)
    out = krn.empty((a.shape[0], b.shape[1]), dtype=T.f32, device=device)
    bench(matmul)(a, b, out, launch=Tiles(out.shape, (128, 128)))
    data.check(out.numpy())
