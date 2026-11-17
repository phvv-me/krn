"""KernelBench level 1, problem 89 in Warp: a chunked prefix sum. Each (row, chunk) totals its CHUNK values, then a
second pass adds the carry of the chunks before it and writes the chunk's prefix."""

import warp as wp
from kbench import setup

wp.set_module_options({"fast_math": False})
DEVICE = "cuda:0" if wp.is_cuda_available() else "cpu"

CHUNK = 256


@wp.kernel
def totals_kernel(x: wp.array2d(dtype=wp.float32), tot: wp.array2d(dtype=wp.float32)):
    r, c = wp.tid()
    n = x.shape[1]
    s = wp.float32(0.0)
    for j in range(CHUNK):
        if c * CHUNK + j < n:
            s += x[r, c * CHUNK + j]
    tot[r, c] = s


@wp.kernel
def scan_kernel(
    x: wp.array2d(dtype=wp.float32),
    tot: wp.array2d(dtype=wp.float32),
    y: wp.array2d(dtype=wp.float32),
):
    r, c = wp.tid()
    n = x.shape[1]
    carry = wp.float32(0.0)
    for k in range(c):
        carry += tot[r, k]
    s = carry
    for j in range(CHUNK):
        col = c * CHUNK + j
        if col < n:
            s += x[r, col]
            y[r, col] = s


def cumsum(x: wp.array) -> wp.array:
    tot = wp.empty((x.shape[0], (x.shape[1] + CHUNK - 1) // CHUNK), dtype=wp.float32, device=DEVICE)
    y = wp.empty_like(x)
    wp.launch(totals_kernel, dim=tot.shape, inputs=[x, tot], device=DEVICE)
    wp.launch(scan_kernel, dim=tot.shape, inputs=[x, tot, y], device=DEVICE)
    wp.synchronize()
    return y


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(bench(cumsum)(wp.array(x, device=DEVICE)).numpy())
