"""KernelBench level 1, problem 88 in Warp: MinGPT's tanh GELU, one thread per element."""

import warp as wp
from kbench import setup

wp.set_module_options({"fast_math": False})
DEVICE = "cuda:0" if wp.is_cuda_available() else "cpu"


@wp.kernel
def new_gelu_kernel(x: wp.array2d(dtype=wp.float32), y: wp.array2d(dtype=wp.float32)):
    i, j = wp.tid()
    v = x[i, j]
    y[i, j] = 0.5 * v * (1.0 + wp.tanh(0.7978845608028654 * (v + 0.044715 * v * v * v)))


def new_gelu(x: wp.array) -> wp.array:
    y = wp.empty_like(x)
    wp.launch(new_gelu_kernel, dim=x.shape, inputs=[x, y], device=DEVICE)
    wp.synchronize()
    return y


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(bench(new_gelu)(wp.array(x, device=DEVICE)).numpy())
