"""KernelBench level 1, problem 1 in krn, the written-kernel route: a tiled GEMM, 64 by 64 output tiles, walking K
in steps of 16, or of 32 for a type stored in a byte, with the stages the compiler takes. The operands multiply in
the type they are stored in, into the accumulator `@` takes (f32 for floats of 32 bits or fewer), and the tile is
stored in the output's type. `_krn_library.py` is the library route, the host call `lib.matmul(a, b)`, and
`_krn_autotune.py` measures a set of schedules before the timed call.
"""

from kbench import setup

import krn
from krn import Matrix, T, Tiles, block, kernel, pipelined, zeros

ROWS = 64
COLS = 64


# The schedule is a fixed one that stays close to the best measured in every cell of the sweep of 2026-11-30
# (roadmap/05-profiling/product-schedules.md): 3 machines (RTX 5080, RTX 4090, M4 Pro), float16, fp8 and fp4, at 1024
# cubed, 4096 cubed and 512 by 4096 by 4096, with the default 128 threads a block. It is within 1.49 times the best
# everywhere and 1.11 times on average. 64 by 128 tiles are closer (1.37 and 1.09), but an output stored in float16
# passes its product tile through shared memory, and that tile does not fit the Apple GPU's 32 KB at 64 by 128.
# A float of 8 bits or fewer takes the matrix instruction that multiplies it as stored where the target has one, which
# is 32 of K deep, so its step is 32.
@kernel
def matmul[E: T.fp, D: T.fp](a: Matrix[E], b: Matrix[E], out: Matrix[D], step: int):
    rows, cols = block.tile(ROWS, COLS)
    total = zeros(ROWS, COLS)
    for ks in pipelined(a.shape[1], step):
        total += a[rows, ks] @ b[ks, cols]
    out[rows, cols] = total


def _output_type(x, dtype):
    """f32 for an input under 2 bytes, since a sum of products below 16 bits does not fit its type; else `dtype`."""
    return T.f32 if x.dtype.itemsize < 2 else dtype


@setup
def check(data, bench, device):
    a, b = (krn.tensor(x, device=device) for x in data.inputs)
    out = krn.empty((a.shape[0], b.shape[1]), dtype=_output_type(data.inputs[0], a.dtype), device=device)
    bench(matmul)(a, b, out, 32 if data.inputs[0].dtype.itemsize == 1 else 16, launch=Tiles(out.shape, (ROWS, COLS)))
    data.check(out.numpy())
