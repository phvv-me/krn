"""KernelBench level 1, problem 38 in krn, the family route: each row is `normalize_rows` called with no center, the
magnitude as its map, a mean as its reduction and the moved value over that mean as what it writes (a 1-norm, `p=1`)."""

from functools import partial

from kbench import setup

import krn
from krn import Matrix, T, kernel, math
from krn.la.lines import normalize_rows, origin, over_root, power

ACC = T.f32


@kernel
def l1_norm[E: T.fp, A: T.fp](x: Matrix[E], y: Matrix[E], acc: type[A]) -> None:
    normalize_rows(x, y, acc, center=origin, by=partial(power, p=1), reduce=math.mean, then=partial(over_root, p=1))


@setup
def check(data, bench, device):
    (x,) = data.inputs
    held = krn.tensor(x, device=device)
    y = krn.empty(held.shape, dtype=held.dtype, device=device)
    bench(l1_norm[device])(held, y, acc=ACC)
    data.check(y.numpy())
