"""KernelBench level 1, problem 27 in krn: SELU through `each`, the maps' family kernel."""

from kbench import setup

import krn
from krn import T, kernel, math
from krn.lib.maps import each

# the scale and alpha of SELU, as torch states them
SCALE = 1.0507009873554805
ALPHA = 1.6732632423543772


@kernel
def selu(v):
    return SCALE * v if v > 0.0 else SCALE * ALPHA * (math.exp(v) - 1.0)


@setup
def check(data, bench, device):
    (x,) = data.inputs
    held = krn.tensor(x, device=device).reshape(-1)
    y = krn.empty(held.shape, dtype=held.dtype, device=device)
    bench(each[device])(held, y, fn=selu, acc=T.f32)
    data.check(y.numpy().reshape(x.shape))
