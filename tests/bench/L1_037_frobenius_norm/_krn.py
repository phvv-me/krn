"""KernelBench level 1, problem 37 in krn, the family route: the whole tensor is one row, and `normalize_rows` called
with no center, the square as its map, a sum as its reduction and the moved value over the root of that sum as what it
writes is its Frobenius normalization. A row this long is split across blocks by the plan, which owns the launches
between the sum and the write.
"""

from functools import partial

from kbench import setup

import krn
from krn import Matrix, T, kernel
from krn.la.lines import normalize_rows, origin, over_root, power, total

ACC = T.f32


@kernel
def frobenius_norm[E: T.fp, A: T.fp](x: Matrix[E], y: Matrix[E], acc: type[A]) -> None:
    normalize_rows(x, y, acc, center=origin, by=partial(power, p=2), reduce=total, then=partial(over_root, p=2))


@setup
def check(data, bench, device):
    (x,) = data.inputs
    whole = krn.tensor(x.reshape(1, -1), device=device)
    y = krn.empty(whole.shape, dtype=whole.dtype, device=device)
    bench(frobenius_norm[device])(whole, y, acc=ACC)
    data.check(y.numpy().reshape(x.shape))
