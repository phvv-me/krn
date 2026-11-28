"""KernelBench level 1, problem 47 in Warp: one thread per (batch, column) output sums the reduced axis serially."""

import warp as wp
from kbench import setup

wp.set_module_options({"fast_math": False})
DEVICE = "cuda:0" if wp.is_cuda_available() else "cpu"


@wp.kernel
def sum_kernel(x: wp.array3d(dtype=wp.float32), y: wp.array2d(dtype=wp.float32)):
    b, j = wp.tid()
    s = wp.float32(0.0)
    for k in range(x.shape[1]):
        s += x[b, k, j]
    y[b, j] = s


def sum_dim1(x: wp.array) -> wp.array:
    y = wp.empty((x.shape[0], x.shape[2]), dtype=wp.float32, device=DEVICE)
    wp.launch(sum_kernel, dim=y.shape, inputs=[x, y], device=DEVICE)
    wp.synchronize()
    return y


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(bench(sum_dim1)(wp.array(x, device=DEVICE)).numpy().reshape(x.shape[0], 1, x.shape[2]))
