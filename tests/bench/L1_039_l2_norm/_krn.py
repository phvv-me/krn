"""KernelBench level 1, problem 39 in krn, the family route: each row is `normalize_rows` called with no center, the
square as its map, a sum as its reduction and the moved value over the root of that sum as what it writes (a 2-norm,
`p=2`). A 3-norm is the same call with `p=3` in both parts."""

from functools import partial

from kbench import setup

import krn
from krn import Matrix, T, kernel
from krn.la.lines import normalize_rows, origin, over_root, power, total

ACC = T.f32


@kernel
def l2_norm[E: T.fp, A: T.fp](x: Matrix[E], y: Matrix[E], acc: type[A]) -> None:
    normalize_rows(x, y, acc, center=origin, by=partial(power, p=2), reduce=total, then=partial(over_root, p=2))


@setup
def check(data, bench, device):
    (x,) = data.inputs
    held = krn.tensor(x, device=device)
    y = krn.empty(held.shape, dtype=held.dtype, device=device)
    bench(l2_norm[device])(held, y, acc=ACC)
    data.check(y.numpy())
