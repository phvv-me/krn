"""KernelBench level 1, problem 30 in krn: Softsign through `each`, the maps' family kernel."""

from kbench import setup

import krn
from krn import T, kernel
from krn.lib.maps import each


@kernel
def softsign(v):
    return v / (1.0 + abs(v))


@setup
def check(data, bench, device):
    (x,) = data.inputs
    held = krn.tensor(x, device=device).reshape(-1)
    y = krn.empty(held.shape, dtype=held.dtype, device=device)
    bench(each[device])(held, y, fn=softsign, acc=T.f32)
    data.check(y.numpy().reshape(x.shape))
