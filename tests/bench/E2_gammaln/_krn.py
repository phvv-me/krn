"""Special function folder E2 in krn: gammaln through `each`, the maps' family kernel."""

from kbench import setup

import krn
from krn import T, kernel, math
from krn.lib.maps import each


@kernel
def gammaln(v):
    return math.gammaln(v)


@setup
def check(data, bench, device):
    (x,) = data.inputs
    held = krn.tensor(x, device=device)
    y = krn.empty(held.shape, dtype=held.dtype, device=device)
    bench(each[device])(held, y, fn=gammaln, acc=T.f32)
    data.check(y.numpy())
