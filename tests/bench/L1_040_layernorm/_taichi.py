"""KernelBench level 1, problem 40 in Taichi: each sample (flattened to N values) is normalized in four kernels. Strided
lanes give partial sums, a second pass gives centered squares, the per-sample statistics follow, then the write."""

import numpy as np
import taichi as ti
from kbench import setup

ti.init(arch=ti.metal if ti.is_arch_supported(ti.metal) else ti.cuda, fast_math=False)

LANES = 256


@ti.kernel
def sums_kernel(
    x: ti.types.ndarray(dtype=ti.f32, ndim=2),
    part_sum: ti.types.ndarray(dtype=ti.f32, ndim=2),
):
    n = x.shape[1]
    for b, lane in part_sum:
        s = 0.0
        for c in range(lane, n, LANES):
            s += x[b, c]
        part_sum[b, lane] = s


@ti.kernel
def squares_kernel(
    x: ti.types.ndarray(dtype=ti.f32, ndim=2),
    part_sum: ti.types.ndarray(dtype=ti.f32, ndim=2),
    part_sq: ti.types.ndarray(dtype=ti.f32, ndim=2),
):
    n = x.shape[1]
    for b, lane in part_sq:
        total = 0.0
        for k in range(LANES):
            total += part_sum[b, k]
        mean = total / ti.cast(n, ti.f32)
        s = 0.0
        for c in range(lane, n, LANES):
            d = x[b, c] - mean
            s += d * d
        part_sq[b, lane] = s


@ti.kernel
def stats_kernel(
    x: ti.types.ndarray(dtype=ti.f32, ndim=2),
    part_sum: ti.types.ndarray(dtype=ti.f32, ndim=2),
    part_sq: ti.types.ndarray(dtype=ti.f32, ndim=2),
    mean: ti.types.ndarray(dtype=ti.f32, ndim=1),
    rstd: ti.types.ndarray(dtype=ti.f32, ndim=1),
):
    n = ti.cast(x.shape[1], ti.f32)
    for b in mean:
        total = 0.0
        var = 0.0
        for k in range(LANES):
            total += part_sum[b, k]
            var += part_sq[b, k]
        mean[b] = total / n
        rstd[b] = 1.0 / ti.sqrt(var / n + 1e-5)


@ti.kernel
def normalize_kernel(
    x: ti.types.ndarray(dtype=ti.f32, ndim=2),
    mean: ti.types.ndarray(dtype=ti.f32, ndim=1),
    rstd: ti.types.ndarray(dtype=ti.f32, ndim=1),
    y: ti.types.ndarray(dtype=ti.f32, ndim=2),
):
    for b, c in y:
        y[b, c] = (x[b, c] - mean[b]) * rstd[b]


def _upload(x: np.ndarray) -> ti.Ndarray:
    arr = ti.ndarray(ti.f32, shape=x.shape)
    arr.from_numpy(x)
    return arr


def layernorm(x: ti.Ndarray) -> ti.Ndarray:
    batch = x.shape[0]
    part_sum = ti.ndarray(ti.f32, shape=(batch, LANES))
    part_sq = ti.ndarray(ti.f32, shape=(batch, LANES))
    mean = ti.ndarray(ti.f32, shape=(batch,))
    rstd = ti.ndarray(ti.f32, shape=(batch,))
    y = ti.ndarray(ti.f32, shape=x.shape)
    sums_kernel(x, part_sum)
    squares_kernel(x, part_sum, part_sq)
    stats_kernel(x, part_sum, part_sq, mean, rstd)
    normalize_kernel(x, mean, rstd, y)
    ti.sync()
    return y


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(bench(layernorm)(_upload(x.reshape(x.shape[0], -1))).to_numpy().reshape(x.shape))
