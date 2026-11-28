"""Elementary function folder E1 in krn: exp through `each`, the maps' family kernel.

The precise route: the folder allows 4 ulp, and the approximate exp grows with |x| (12 ulp at x = 20 on the M4 Pro)."""

from kbench import setup

import krn
from krn import T, kernel, math
from krn.lib.maps import each


@kernel
def exp(v):
    return math.exp(v, method="precise")


@setup
def check(data, bench, device):
    (x,) = data.inputs
    held = krn.tensor(x, device=device)
    y = krn.empty(held.shape, dtype=held.dtype, device=device)
    bench(each[device])(held, y, fn=exp, acc=T.f32)
    data.check(y.numpy())
