"""KernelBench level 1, problem 1 in krn, the written-kernel route: a tiled GEMM, 64 by 64 output tiles, walking K
in steps of 16. The operands are converted to the type `compute` names before the product, whose accumulator is the
one `@` takes (f32 for floats of 32 bits or fewer), and the tile is stored in the output's type.
`_krn_library.py` is the library route, the host call `lib.matmul(a, b)`.
"""

from kbench import setup

import krn
from krn import Matrix, T, Tiles, block, kernel, pipelined, zeros

COMPUTE = T.f32
TILE = 64


# The tile is the best measured admitted tile on the Apple GPU (M4 Pro), at 4096^3, same process, median of five,
# on 2026-11-14: 64 by 64 runs in 30 ms, 32 by 32 in 46 ms, 128 by 64 in 34 ms and 128 by 128 in 60 ms, each on the
# matrix unit with its accumulators kept in the simdgroups. torch MPS takes 25 ms. The NVIDIA cards have not run this
# tile yet.
@kernel
def matmul[E: T.fp, D: T.fp, C: T.fp](a: Matrix[E], b: Matrix[E], out: Matrix[D], compute: type[C]):
    rows, cols = block.tile(TILE, TILE)
    total = zeros(TILE, TILE)
    for ks in pipelined(a.shape[1], 16):
        total += a[rows, ks].to(compute) @ b[ks, cols].to(compute)
    out[rows, cols] = total


def _output_type(x, dtype):
    """f32 for an input under 2 bytes, since a sum of products below 16 bits does not fit its type; else `dtype`."""
    return T.f32 if x.dtype.itemsize < 2 else dtype


@setup
def check(data, bench, device):
    a, b = (krn.tensor(x, device=device) for x in data.inputs)
    out = krn.empty((a.shape[0], b.shape[1]), dtype=_output_type(data.inputs[0], a.dtype), device=device)
    bench(matmul)(a, b, out, launch=Tiles(out.shape, (TILE, TILE)), compute=COMPUTE)
    data.check(out.numpy())
