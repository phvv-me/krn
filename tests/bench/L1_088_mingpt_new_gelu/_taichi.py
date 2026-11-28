"""KernelBench level 1, problem 88 in Taichi: MinGPT's tanh GELU, one thread per element."""

import numpy as np
import taichi as ti
from kbench import setup

ti.init(arch=ti.metal if ti.is_arch_supported(ti.metal) else ti.cuda, fast_math=False)


@ti.kernel
def new_gelu_kernel(
    x: ti.types.ndarray(dtype=ti.f32, ndim=2),
    y: ti.types.ndarray(dtype=ti.f32, ndim=2),
):
    for i, j in y:
        v = x[i, j]
        y[i, j] = 0.5 * v * (1.0 + ti.tanh(0.7978845608028654 * (v + 0.044715 * v * v * v)))


def _upload(x: np.ndarray) -> ti.Ndarray:
    arr = ti.ndarray(ti.f32, shape=x.shape)
    arr.from_numpy(x)
    return arr


def new_gelu(x: ti.Ndarray) -> ti.Ndarray:
    y = ti.ndarray(ti.f32, shape=x.shape)
    new_gelu_kernel(x, y)
    ti.sync()
    return y


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(bench(new_gelu)(_upload(x)).to_numpy())
