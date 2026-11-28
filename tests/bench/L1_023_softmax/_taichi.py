"""KernelBench level 1, problem 23 in Taichi: a row softmax in three kernels. Each row splits over LANES strided lanes,
each lane keeps an online maximum and scaled sum, lanes combine per row, a last pass writes probabilities."""

import numpy as np
import taichi as ti
from kbench import setup

ti.init(arch=ti.metal if ti.is_arch_supported(ti.metal) else ti.cuda, fast_math=False)

LANES = 256


@ti.kernel
def lane_stats_kernel(
    x: ti.types.ndarray(dtype=ti.f32, ndim=2),
    top: ti.types.ndarray(dtype=ti.f32, ndim=2),
    tot: ti.types.ndarray(dtype=ti.f32, ndim=2),
):
    n = x.shape[1]
    for r, lane in top:
        m = x[r, lane]
        s = 0.0
        for c in range(lane, n, LANES):
            m_new = ti.max(m, x[r, c])
            s = s * ti.exp(m - m_new) + ti.exp(x[r, c] - m_new)
            m = m_new
        top[r, lane] = m
        tot[r, lane] = s


@ti.kernel
def combine_kernel(
    top: ti.types.ndarray(dtype=ti.f32, ndim=2),
    tot: ti.types.ndarray(dtype=ti.f32, ndim=2),
    row_max: ti.types.ndarray(dtype=ti.f32, ndim=1),
    row_sum: ti.types.ndarray(dtype=ti.f32, ndim=1),
):
    for r in row_max:
        m = top[r, 0]
        for lane in range(LANES):
            m = ti.max(m, top[r, lane])
        s = 0.0
        for lane in range(LANES):
            s += tot[r, lane] * ti.exp(top[r, lane] - m)
        row_max[r] = m
        row_sum[r] = s


@ti.kernel
def write_kernel(
    x: ti.types.ndarray(dtype=ti.f32, ndim=2),
    row_max: ti.types.ndarray(dtype=ti.f32, ndim=1),
    row_sum: ti.types.ndarray(dtype=ti.f32, ndim=1),
    y: ti.types.ndarray(dtype=ti.f32, ndim=2),
):
    for r, c in y:
        y[r, c] = ti.exp(x[r, c] - row_max[r]) / row_sum[r]


def _upload(x: np.ndarray) -> ti.Ndarray:
    arr = ti.ndarray(ti.f32, shape=x.shape)
    arr.from_numpy(x)
    return arr


def softmax(x: ti.Ndarray) -> ti.Ndarray:
    rows = x.shape[0]
    top = ti.ndarray(ti.f32, shape=(rows, LANES))
    tot = ti.ndarray(ti.f32, shape=(rows, LANES))
    row_max = ti.ndarray(ti.f32, shape=(rows,))
    row_sum = ti.ndarray(ti.f32, shape=(rows,))
    y = ti.ndarray(ti.f32, shape=x.shape)
    lane_stats_kernel(x, top, tot)
    combine_kernel(top, tot, row_max, row_sum)
    write_kernel(x, row_max, row_sum, y)
    ti.sync()
    return y


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(bench(softmax)(_upload(x)).to_numpy())
