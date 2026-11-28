"""KernelBench level 1, problem 89 in Taichi: a chunked prefix sum. Each (row, chunk) totals its CHUNK values, then a
second pass adds the carry of the chunks before it and writes the chunk's prefix."""

import numpy as np
import taichi as ti
from kbench import setup

ti.init(arch=ti.metal if ti.is_arch_supported(ti.metal) else ti.cuda, fast_math=False)

CHUNK = 256


@ti.kernel
def totals_kernel(
    x: ti.types.ndarray(dtype=ti.f32, ndim=2),
    tot: ti.types.ndarray(dtype=ti.f32, ndim=2),
):
    n = x.shape[1]
    for r, c in tot:
        s = 0.0
        for j in range(CHUNK):
            if c * CHUNK + j < n:
                s += x[r, c * CHUNK + j]
        tot[r, c] = s


@ti.kernel
def scan_kernel(
    x: ti.types.ndarray(dtype=ti.f32, ndim=2),
    tot: ti.types.ndarray(dtype=ti.f32, ndim=2),
    y: ti.types.ndarray(dtype=ti.f32, ndim=2),
):
    n = x.shape[1]
    for r, c in tot:
        carry = 0.0
        for k in range(c):
            carry += tot[r, k]
        s = carry
        for j in range(CHUNK):
            col = c * CHUNK + j
            if col < n:
                s += x[r, col]
                y[r, col] = s


def _upload(x: np.ndarray) -> ti.Ndarray:
    arr = ti.ndarray(ti.f32, shape=x.shape)
    arr.from_numpy(x)
    return arr


def cumsum(x: ti.Ndarray) -> ti.Ndarray:
    tot = ti.ndarray(ti.f32, shape=(x.shape[0], (x.shape[1] + CHUNK - 1) // CHUNK))
    y = ti.ndarray(ti.f32, shape=x.shape)
    totals_kernel(x, tot)
    scan_kernel(x, tot, y)
    ti.sync()
    return y


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(bench(cumsum)(_upload(x)).to_numpy())
