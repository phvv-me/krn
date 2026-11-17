"""KernelBench level 1, problem 1 in Taichi: one thread per output entry sums the K products of its row and column."""

import numpy as np
import taichi as ti
from kbench import setup

ti.init(arch=ti.metal if ti.is_arch_supported(ti.metal) else ti.cuda, fast_math=False)


@ti.kernel
def matmul_kernel(
    a: ti.types.ndarray(dtype=ti.f32, ndim=2),
    b: ti.types.ndarray(dtype=ti.f32, ndim=2),
    c: ti.types.ndarray(dtype=ti.f32, ndim=2),
):
    for i, j in c:
        s = 0.0
        for k in range(a.shape[1]):
            s += a[i, k] * b[k, j]
        c[i, j] = s


def _upload(x: np.ndarray) -> ti.Ndarray:
    arr = ti.ndarray(ti.f32, shape=x.shape)
    arr.from_numpy(x)
    return arr


def matmul(a: ti.Ndarray, b: ti.Ndarray) -> ti.Ndarray:
    c = ti.ndarray(ti.f32, shape=(a.shape[0], b.shape[1]))
    matmul_kernel(a, b, c)
    ti.sync()
    return c


@setup
def check(data, bench):
    a, b = data.inputs
    data.check(bench(matmul)(_upload(a), _upload(b)).to_numpy())
