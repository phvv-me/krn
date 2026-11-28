"""KernelBench level 1, problem 26 in Taichi: the exact GELU, x * Phi(x), with erf written out below."""

import numpy as np
import taichi as ti
from kbench import setup

ti.init(arch=ti.metal if ti.is_arch_supported(ti.metal) else ti.cuda, fast_math=False)


@ti.func
def _erf(v: ti.f32) -> ti.f32:
    """Abramowitz and Stegun 7.1.26 (absolute error 1.5e-7), since Taichi has no erf at this revision."""
    t = 1.0 / (1.0 + 0.3275911 * ti.abs(v))
    p = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))))
    e = 1.0 - p * ti.exp(-v * v)
    return ti.select(v >= 0, e, -e)


@ti.kernel
def gelu_kernel(
    x: ti.types.ndarray(dtype=ti.f32, ndim=2),
    y: ti.types.ndarray(dtype=ti.f32, ndim=2),
):
    for i, j in y:
        v = x[i, j]
        y[i, j] = 0.5 * v * (1.0 + _erf(v * 0.7071067811865476))


def _upload(x: np.ndarray) -> ti.Ndarray:
    arr = ti.ndarray(ti.f32, shape=x.shape)
    arr.from_numpy(x)
    return arr


def gelu(x: ti.Ndarray) -> ti.Ndarray:
    y = ti.ndarray(ti.f32, shape=x.shape)
    gelu_kernel(x, y)
    ti.sync()
    return y


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(bench(gelu)(_upload(x)).to_numpy())
