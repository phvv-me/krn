"""C = A @ B and C = A.T @ B in Warp: one thread per output entry sums the K products of its row and column."""

from functools import partial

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


@wp.kernel
def transposed_kernel(
    a: wp.array2d(dtype=wp.float32),
    b: wp.array2d(dtype=wp.float32),
    c: wp.array2d(dtype=wp.float32),
):
    i, j = wp.tid()
    s = wp.float32(0.0)
    for k in range(a.shape[0]):
        s += a[k, i] * b[k, j]
    c[i, j] = s


def matmul(a: wp.array, b: wp.array, transposed: bool) -> wp.array:
    c = wp.empty((a.shape[1 if transposed else 0], b.shape[1]), dtype=wp.float32, device=DEVICE)
    wp.launch(transposed_kernel if transposed else matmul_kernel, dim=c.shape, inputs=[a, b, c], device=DEVICE)
    wp.synchronize()
    return c


@setup
def check(data, bench):
    a, b = (wp.array(x, device=DEVICE) for x in data.inputs)
    data.check(bench(partial(matmul, **data.params))(a, b).numpy())
