"""KernelBench level 1, problem 47 in Taichi: one thread per (batch, column) output sums the reduced axis serially."""

import numpy as np
import taichi as ti
from kbench import setup

ti.init(arch=ti.metal if ti.is_arch_supported(ti.metal) else ti.cuda, fast_math=False)


@ti.kernel
def sum_kernel(
    x: ti.types.ndarray(dtype=ti.f32, ndim=3),
    y: ti.types.ndarray(dtype=ti.f32, ndim=2),
):
    for b, j in y:
        s = 0.0
        for k in range(x.shape[1]):
            s += x[b, k, j]
        y[b, j] = s


def _upload(x: np.ndarray) -> ti.Ndarray:
    arr = ti.ndarray(ti.f32, shape=x.shape)
    arr.from_numpy(x)
    return arr


def sum_dim1(x: ti.Ndarray) -> ti.Ndarray:
    y = ti.ndarray(ti.f32, shape=(x.shape[0], x.shape[2]))
    sum_kernel(x, y)
    ti.sync()
    return y


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(bench(sum_dim1)(_upload(x)).to_numpy().reshape(x.shape[0], 1, x.shape[2]))
