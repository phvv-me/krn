"""KernelBench level 1, problem 1 in Warp: one thread per output entry sums the K products of its row and column."""

import warp as wp
from kbench import setup

wp.set_module_options({"fast_math": False})
DEVICE = "cuda:0" if wp.is_cuda_available() else "cpu"


@wp.kernel
def matmul_kernel(
    a: wp.array2d(dtype=wp.float32),
    b: wp.array2d(dtype=wp.float32),
    c: wp.array2d(dtype=wp.float32),
):
    i, j = wp.tid()
    s = wp.float32(0.0)
    for k in range(a.shape[1]):
        s += a[i, k] * b[k, j]
    c[i, j] = s


def matmul(a: wp.array, b: wp.array) -> wp.array:
    c = wp.empty((a.shape[0], b.shape[1]), dtype=wp.float32, device=DEVICE)
    wp.launch(matmul_kernel, dim=c.shape, inputs=[a, b, c], device=DEVICE)
    wp.synchronize()
    return c


@setup
def check(data, bench):
    a, b = data.inputs
    data.check(bench(matmul)(wp.array(a, device=DEVICE), wp.array(b, device=DEVICE)).numpy())
