"""KernelBench level 1, problem 40 in krn, the family route: LayerNorm over the three trailing axes. The host flattens
each sample to one row, a view for contiguous input, and each row is `normalize_rows` called with the mean as its
center, the square as its map, a mean as its reduction and the moved value over the root of that mean plus eps as what
it writes. The accumulator type is the argument `acc`, f32 here."""

from functools import partial

from kbench import setup

import krn
from krn import Matrix, kernel, math
from krn import types as T
from krn.la.lines import normalize_rows, over_root, power

ACC = T.f32


@kernel
def layer_norm_rows[E: T.fp, A: T.fp](x: Matrix[E], y: Matrix[E], acc: type[A]) -> None:
    normalize_rows(
        x, y, acc, center=math.mean, by=partial(power, p=2), reduce=math.mean, then=partial(over_root, p=2, eps=1e-5)
    )


@setup
def check(data, bench, device):
    (x,) = data.inputs
    rows = krn.tensor(x.reshape(x.shape[0], -1), device=device)
    y = krn.empty(rows.shape, dtype=rows.dtype, device=device)
    bench(layer_norm_rows[device])(rows, y, acc=ACC)
    data.check(y.numpy().reshape(x.shape))
