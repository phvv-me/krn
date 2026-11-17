"""KernelBench level 1, problem 1 in krn, the written-kernel route: a tiled GEMM, 64 by 64 output tiles, walking K
in steps of 16 into a float32 accumulator. `_krn_library.py` is the library route, the host call `lib.matmul(a, b)`.
"""

from kbench import setup

import krn
from krn import Matrix, T, Tiles, block, kernel, pipelined, zeros


# The tile is the best measured admitted tile on the Apple GPU (M4 Pro), at 4096^3, same process, median of five,
# on 2026-11-14: 64 by 64 runs in 30 ms, 32 by 32 in 46 ms, 128 by 64 in 34 ms and 128 by 128 in 60 ms, each on the
# matrix unit with its accumulators kept in the simdgroups. torch MPS takes 25 ms. The NVIDIA cards have not run this
# tile yet.
@kernel
def matmul(a: Matrix[T.f32], b: Matrix[T.f32], out: Matrix[T.f32]):
    rows, cols = block.tile(64, 64)
    acc = zeros(T.f32, 64, 64)
    for ks in pipelined(a.shape[1], 16):
        acc += a[rows, ks] @ b[ks, cols]
    out[rows, cols] = acc


@setup
def check(data, bench, device):
    a, b = (krn.tensor(x, device=device) for x in data.inputs)
    out = krn.empty((a.shape[0], b.shape[1]), dtype=T.f32, device=device)
    bench(matmul)(a, b, out, launch=Tiles(out.shape, (64, 64)))
    data.check(out.numpy())
