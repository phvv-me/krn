"""Write a tiled GEMM, C = A @ B with float16 inputs and float32 accumulation, and check a ragged shape

Each block owns one tile of C, the array the kernel allocates with `empty((a.shape[0], b.shape[1]), dtype=a.dtype)` and
returns. It walks K in steps of `bk`, multiplies a row strip of A by a column strip of B into a float32 accumulator, and
stores the accumulator rounded to the element type of A once at the end. The launch is inferred from the output and the
tile, so there is no `launch=`. The shape M = 50, N = 38, K = 70 has no dimension that is a multiple of
a tile, so the ragged edge is part of the product. The result is checked against a float32 NumPy product of the same
float16 inputs. The accumulator is exact to float32 rounding, so the only rounding left is the final float16 store,
which is at most one part in 2048 of each value: the tolerance is a relative 2**-10, with an absolute floor of 1e-3
for the values near zero.

Milestone: 6
Topics: GEMM, tiles, pipelined loops, float32 accumulation, inferred launch geometry
Needs: 110_language_write_gelu_with_a_bias_in_tile_style
"""

import logging

import numpy as np

import krn
from krn import Const, block, empty, kernel, pipelined, struct, zeros
from krn import types as T

log = logging.getLogger("600_dense_write_a_tiled_gemm")


@struct
class Tiling:
    bm: Const[int] = 128
    bn: Const[int] = 128
    bk: Const[int] = 32


@kernel
def matmul(t: Tiling, a, b):
    c = empty((a.shape[0], b.shape[1]), dtype=a.dtype)
    rows, cols = block.tile(t.bm, t.bn)
    acc = zeros(T.f32, t.bm, t.bn)
    for ks in pipelined(a.shape[1], t.bk):
        acc += a[rows, ks] @ b[ks, cols]
    c[rows, cols] = acc.to(a.dtype)
    return c


def main() -> None:
    device = krn.device()
    level = f"[device {device.target.arch}]"
    rng = np.random.default_rng(0)
    m, n, k = 50, 38, 70  # none a multiple of a tile: the ragged edge is part of the product
    a_host = rng.standard_normal((m, k)).astype(np.float16)
    b_host = rng.standard_normal((k, n)).astype(np.float16)
    c = matmul(Tiling(bm=16, bn=16, bk=8), a_host, b_host).numpy()
    want = a_host.astype(np.float32) @ b_host.astype(np.float32)
    np.testing.assert_allclose(c.astype(np.float32), want, rtol=2**-10, atol=1e-3)
    log.info("%s matmul %dx%dx%d (float16 in, float32 accumulate) agrees with numpy", level, m, n, k)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
