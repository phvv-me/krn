"""KernelBench level 1, problem 34 in krn, the family route: the rows are the (sample, channel) planes, flattened, and
each is `normalize_rows` called with the mean as its center, the square as its map, a mean as its reduction and the
moved value over the root of that mean plus eps as what it writes: the layer norm's parts on another view.
"""

from functools import partial

from kbench import setup

import krn
from krn import Matrix, T, kernel, math
from krn.la.lines import normalize_rows, over_root, power

ACC = T.f32


@kernel
def instance_norm[E: T.fp, A: T.fp](x: Matrix[E], y: Matrix[E], acc: type[A]) -> None:
    normalize_rows(
        x, y, acc, center=math.mean, by=partial(power, p=2), reduce=math.mean, then=partial(over_root, p=2, eps=1e-5)
    )


@setup
def check(data, bench, device):
    (x,) = data.inputs
    rows = x.reshape(-1, x.shape[2] * x.shape[3])
    held = krn.tensor(rows, device=device)
    y = krn.empty(held.shape, dtype=held.dtype, device=device)
    bench(instance_norm[device])(held, y, acc=ACC)
    data.check(y.numpy().reshape(x.shape))
