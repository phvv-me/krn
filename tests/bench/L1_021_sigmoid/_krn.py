"""KernelBench level 1, problem 21 in krn: Sigmoid through `each`, the maps' family kernel."""

from kbench import setup

import krn
from krn import T, kernel, math
from krn.lib.maps import each


@kernel
def sigmoid(v):
    return math.sigmoid(v)


@setup
def check(data, bench, device):
    (x,) = data.inputs
    held = krn.tensor(x, device=device).reshape(-1)
    y = krn.empty(held.shape, dtype=held.dtype, device=device)
    bench(each[device])(held, y, fn=sigmoid, acc=T.f32)
    data.check(y.numpy().reshape(x.shape))
