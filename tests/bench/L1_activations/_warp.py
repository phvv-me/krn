"""The two GELUs in Warp with the builtin erf and tanh, one thread per element. Nothing in the call synchronizes:
Warp launches on the primary context, whose synchronize the harness calls, and on the CPU a launch returns when done."""

from functools import partial

import warp as wp
from kbench import setup

wp.set_module_options({"fast_math": False})
DEVICE = "cuda:0" if wp.is_cuda_available() else "cpu"


@wp.kernel
def gelu(x: wp.array2d(dtype=wp.float32), y: wp.array2d(dtype=wp.float32)):
    i, j = wp.tid()
    v = x[i, j]
    y[i, j] = 0.5 * v * (1.0 + wp.erf(v * 0.7071067811865476))


@wp.kernel
def new_gelu(x: wp.array2d(dtype=wp.float32), y: wp.array2d(dtype=wp.float32)):
    i, j = wp.tid()
    v = x[i, j]
    y[i, j] = 0.5 * v * (1.0 + wp.tanh(0.7978845608028654 * (v + 0.044715 * v * v * v)))


KERNELS = {"gelu": gelu, "new_gelu": new_gelu}


def activation(function: str, x: wp.array) -> wp.array:
    y = wp.empty_like(x)
    wp.launch(KERNELS[function], dim=x.shape, inputs=[x, y], device=DEVICE)
    return y


@setup
def check(data, bench):
    (x,) = data.inputs
    data.check(bench(partial(activation, data.params["function"]))(wp.array(x, device=DEVICE)).numpy())
