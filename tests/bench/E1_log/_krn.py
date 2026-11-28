"""Elementary function folder E1 in krn: log through `each`, the maps' family kernel.

The precise route: the folder allows 4 ulp, and NVIDIA's approximate log is 9e-7 off."""

from kbench import setup

import krn
from krn import T, kernel, math
from krn.lib.maps import each


@kernel
def log(v):
    return math.log(v, method="precise")


@setup
def check(data, bench, device):
    (x,) = data.inputs
    held = krn.tensor(x, device=device)
    y = krn.empty(held.shape, dtype=held.dtype, device=device)
    bench(each[device])(held, y, fn=log, acc=T.f32)
    data.check(y.numpy())
