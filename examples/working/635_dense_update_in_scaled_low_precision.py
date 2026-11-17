"""Scaled low precision update: C - (U V^T) * scale_u * scale_v with 8-bit float operands and float32 accumulation

This is the trailing update of LU and Cholesky, the step that subtracts a product of two panels from the matrix that
holds them. The operands are float8 e4m3fn codes already chosen by the caller, so packing and scale choice belong to
the preparation step; the kernel converts each code to float32, accumulates the product in float32 over the K tiles,
and rounds the result once to the output type. The scales are applied after the product, so a scale that is constant
over K can factor out of the dot, as it does here. The tiny case is the sketch's: C filled with 100, U = [[1, 2],
[3, 4]], V = [[5, 7], [6, 8]] and both scales 0.5 and 2 give [[81, 78], [57, 50]], since U V^T = [[19, 22], [43, 50]]
and the scales multiply to one. The second case is ragged in every dimension and checked exactly against NumPy in
float64, because its codes are small integers, which e4m3 holds exactly. On a target without a native float8
conversion the codes are converted in software and the run warns, naming the target and the native one.

Milestone: 6
Topics: low precision operands, scaled updates, float32 accumulation, trailing updates
Needs: 600_dense_write_a_tiled_gemm
"""

import logging

import ml_dtypes
import numpy as np

import krn
from krn import Const, Matrix, block, empty, kernel, pipelined, struct, zeros
from krn import types as T

log = logging.getLogger("635_dense_update_in_scaled_low_precision")


@struct
class Tiling:
    bm: Const[int] = 16
    bn: Const[int] = 16
    bk: Const[int] = 8


@kernel
def update(t: Tiling, c, u, w, scale_u: T.f32, scale_v: T.f32) -> Matrix[T.f32]:
    out = empty((c.shape[0], c.shape[1]), dtype=T.f32)
    rows, cols = block.tile(t.bm, t.bn)
    acc = zeros(T.f32, t.bm, t.bn)
    for ks in pipelined(u.shape[1], t.bk):
        acc += u[rows, ks].to(T.f32) @ w[ks, cols].to(T.f32)
    out[rows, cols] = c[rows, cols] - acc * (scale_u * scale_v)
    return out


def main() -> None:
    device = krn.device()
    level = f"[device {device.target.arch}]"
    e4m3 = ml_dtypes.float8_e4m3fn
    tiny_u = np.array([[1, 2], [3, 4]], e4m3)
    tiny_v = np.array([[5, 7], [6, 8]], e4m3)
    tiny_c = np.full((2, 2), 100, np.float32)
    tiny = update(Tiling(bm=2, bn=2, bk=1), tiny_c, tiny_u, np.ascontiguousarray(tiny_v.T), 0.5, 2.0).numpy()
    np.testing.assert_array_equal(tiny, [[81, 78], [57, 50]])
    log.info("%s C = 100, scales 0.5 and 2: [[81, 78], [57, 50]] as the sketch expects", level)

    rng = np.random.default_rng(0)
    m, n, k = 37, 23, 50  # ragged in every dimension against the 16 and 8 tiles
    u = rng.integers(-4, 5, (m, k)).astype(np.float32).astype(e4m3)
    v = rng.integers(-4, 5, (n, k)).astype(np.float32).astype(e4m3)
    c = rng.integers(-100, 101, (m, n)).astype(np.float32)
    scale_u, scale_v = 0.5, 4.0
    got = update(Tiling(), c, u, np.ascontiguousarray(v.T), scale_u, scale_v).numpy()
    want = c.astype(np.float64) - (u.astype(np.float64) @ v.astype(np.float64).T) * (scale_u * scale_v)
    error = float(np.abs(got - want).max())
    assert error == 0.0, error
    log.info("%s update %dx%dx%d with e4m3 operands: max abs error %.1e, exact", level, m, n, k, error)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
