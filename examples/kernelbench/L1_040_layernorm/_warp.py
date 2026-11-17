"""KernelBench level 1, problem 40 in Warp: each sample (flattened to N values) is normalized in four kernels. Strided
lanes give partial sums, a second pass gives centered squares, the per-sample statistics follow, then the write."""

import warp as wp
from kbench import setup

wp.set_module_options({"fast_math": False})
DEVICE = "cuda:0" if wp.is_cuda_available() else "cpu"

LANES = 256


@wp.kernel
def sums_kernel(x: wp.array2d(dtype=wp.float32), part_sum: wp.array2d(dtype=wp.float32)):
    b, lane = wp.tid()
    n = x.shape[1]
    s = wp.float32(0.0)
    for c in range(lane, n, LANES):
        s += x[b, c]
    part_sum[b, lane] = s


@wp.kernel
def squares_kernel(
    x: wp.array2d(dtype=wp.float32),
    part_sum: wp.array2d(dtype=wp.float32),
    part_sq: wp.array2d(dtype=wp.float32),
):
    b, lane = wp.tid()
    n = x.shape[1]
    total = wp.float32(0.0)
    for k in range(LANES):
        total += part_sum[b, k]
    mean = total / wp.float32(n)
    s = wp.float32(0.0)
    for c in range(lane, n, LANES):
        d = x[b, c] - mean
        s += d * d
    part_sq[b, lane] = s


@wp.kernel
def stats_kernel(
    x: wp.array2d(dtype=wp.float32),
    part_sum: wp.array2d(dtype=wp.float32),
    part_sq: wp.array2d(dtype=wp.float32),
    mean: wp.array(dtype=wp.float32),
    rstd: wp.array(dtype=wp.float32),
):
    b = wp.tid()
    n = wp.float32(x.shape[1])
    total = wp.float32(0.0)
    var = wp.float32(0.0)
    for k in range(LANES):
        total += part_sum[b, k]
        var += part_sq[b, k]
    mean[b] = total / n
    rstd[b] = 1.0 / wp.sqrt(var / n + 1e-5)


@wp.kernel
def normalize_kernel(
    x: wp.array2d(dtype=wp.float32),
    mean: wp.array(dtype=wp.float32),
    rstd: wp.array(dtype=wp.float32),
    y: wp.array2d(dtype=wp.float32),
):
    b, c = wp.tid()
    y[b, c] = (x[b, c] - mean[b]) * rstd[b]


def layernorm(x: wp.array) -> wp.array:
    batch = x.shape[0]
    part_sum = wp.empty((batch, LANES), dtype=wp.float32, device=DEVICE)
    part_sq = wp.empty((batch, LANES), dtype=wp.float32, device=DEVICE)
    mean = wp.empty(batch, dtype=wp.float32, device=DEVICE)
    rstd = wp.empty(batch, dtype=wp.float32, device=DEVICE)
    y = wp.empty_like(x)
    wp.launch(sums_kernel, dim=(batch, LANES), inputs=[x, part_sum], device=DEVICE)
    wp.launch(squares_kernel, dim=(batch, LANES), inputs=[x, part_sum, part_sq], device=DEVICE)
    wp.launch(stats_kernel, dim=batch, inputs=[x, part_sum, part_sq, mean, rstd], device=DEVICE)
    wp.launch(normalize_kernel, dim=x.shape, inputs=[x, mean, rstd, y], device=DEVICE)
    wp.synchronize()
    return y


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(bench(layernorm)(wp.array(x.reshape(x.shape[0], -1), device=DEVICE)).numpy().reshape(x.shape))
