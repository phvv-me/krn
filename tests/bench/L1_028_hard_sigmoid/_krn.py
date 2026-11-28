"""KernelBench level 1, problem 28 in krn: HardSigmoid through `each`, the maps' family kernel."""

from kbench import setup

import krn
from krn import T, kernel
from krn.lib.maps import each


@kernel
def hard_sigmoid(v):
    return min(max(v / 6.0 + 0.5, 0.0), 1.0)


@setup
def check(data, bench, device):
    (x,) = data.inputs
    held = krn.tensor(x, device=device).reshape(-1)
    y = krn.empty(held.shape, dtype=held.dtype, device=device)
    bench(each[device])(held, y, fn=hard_sigmoid, acc=T.f32)
    data.check(y.numpy().reshape(x.shape))
