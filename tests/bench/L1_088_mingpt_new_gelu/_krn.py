"""KernelBench level 1, problem 88 in krn: MinGPT's tanh GELU through `each`, the maps' family kernel.

The constant 0.7978845608028654 is sqrt(2 / pi). The tanh is the precise version: the approximate one is an NVIDIA
instruction thousands of ulp from the value near zero, outside the agreement bound of this problem.
"""

from kbench import setup

import krn
from krn import T, kernel, math
from krn.lib.maps import each


@kernel
def new_gelu(v):
    return 0.5 * v * (1.0 + math.tanh(0.7978845608028654 * (v + 0.044715 * v * v * v), method="precise"))


@setup
def check(data, bench, device):
    (x,) = data.inputs
    held = krn.tensor(x, device=device).reshape(-1)
    y = krn.empty(held.shape, dtype=held.dtype, device=device)
    bench(each[device])(held, y, fn=new_gelu, acc=T.f32)
    data.check(y.numpy().reshape(x.shape))
