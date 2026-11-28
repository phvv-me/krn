"""KernelBench level 1, problem 26 in Warp: the exact GELU, x * Phi(x), with the builtin erf, one thread per element.
Nothing in the call synchronizes: Warp launches on the primary context, whose synchronize the harness calls, and on the
CPU a launch returns when it is done."""

import warp as wp
from kbench import setup

wp.set_module_options({"fast_math": False})
DEVICE = "cuda:0" if wp.is_cuda_available() else "cpu"


@wp.kernel
def gelu_kernel(x: wp.array2d(dtype=wp.float32), y: wp.array2d(dtype=wp.float32)):
    i, j = wp.tid()
    v = x[i, j]
    y[i, j] = 0.5 * v * (1.0 + wp.erf(v * 0.7071067811865476))


def gelu(x: wp.array) -> wp.array:
    y = wp.empty_like(x)
    wp.launch(gelu_kernel, dim=x.shape, inputs=[x, y], device=DEVICE)
    return y


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(bench(gelu)(wp.array(x, device=DEVICE)).numpy())
