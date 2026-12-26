"""KernelBench level 1, problem 23 in Warp: a row softmax in three kernels. Each row splits over LANES strided lanes,
each lane keeps an online maximum and scaled sum, lanes combine per row, a last pass writes probabilities. Nothing in
the call synchronizes: Warp launches on the primary context, whose synchronize the harness calls, and on the CPU a
launch returns when it is done."""

import warp as wp
from kbench import setup

wp.set_module_options({"fast_math": False})
DEVICE = "cuda:0" if wp.is_cuda_available() else "cpu"

LANES = 256


@wp.kernel
def lane_stats_kernel(
    x: wp.array2d(dtype=wp.float32),
    top: wp.array2d(dtype=wp.float32),
    tot: wp.array2d(dtype=wp.float32),
):
    r, lane = wp.tid()
    n = x.shape[1]
    m = x[r, lane]
    s = wp.float32(0.0)
    for c in range(lane, n, LANES):
        m_new = wp.max(m, x[r, c])
        s = s * wp.exp(m - m_new) + wp.exp(x[r, c] - m_new)
        m = m_new
    top[r, lane] = m
    tot[r, lane] = s


@wp.kernel
def combine_kernel(
    top: wp.array2d(dtype=wp.float32),
    tot: wp.array2d(dtype=wp.float32),
    row_max: wp.array(dtype=wp.float32),
    row_sum: wp.array(dtype=wp.float32),
):
    r = wp.tid()
    m = top[r, 0]
    for lane in range(LANES):
        m = wp.max(m, top[r, lane])
    s = wp.float32(0.0)
    for lane in range(LANES):
        s += tot[r, lane] * wp.exp(top[r, lane] - m)
    row_max[r] = m
    row_sum[r] = s


@wp.kernel
def write_kernel(
    x: wp.array2d(dtype=wp.float32),
    row_max: wp.array(dtype=wp.float32),
    row_sum: wp.array(dtype=wp.float32),
    y: wp.array2d(dtype=wp.float32),
):
    r, c = wp.tid()
    y[r, c] = wp.exp(x[r, c] - row_max[r]) / row_sum[r]


def softmax(x: wp.array) -> wp.array:
    rows = x.shape[0]
    top = wp.empty((rows, LANES), dtype=wp.float32, device=DEVICE)
    tot = wp.empty((rows, LANES), dtype=wp.float32, device=DEVICE)
    row_max = wp.empty(rows, dtype=wp.float32, device=DEVICE)
    row_sum = wp.empty(rows, dtype=wp.float32, device=DEVICE)
    y = wp.empty_like(x)
    wp.launch(lane_stats_kernel, dim=(rows, LANES), inputs=[x, top, tot], device=DEVICE)
    wp.launch(combine_kernel, dim=rows, inputs=[top, tot, row_max, row_sum], device=DEVICE)
    wp.launch(write_kernel, dim=x.shape, inputs=[x, row_max, row_sum, y], device=DEVICE)
    return y


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(bench(softmax)(wp.array(x, device=DEVICE)).numpy())
