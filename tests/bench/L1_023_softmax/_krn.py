"""KernelBench level 1, problem 23 in krn, the family route: the softmax of each row is `normalize_rows`, the one kernel
of every normalization along a row, called with the row maximum as its center, `exp` as its map, a sum as its reduction
and a quotient as what it writes. The accumulator type is the argument `acc`, f32 here.
`_krn_library.py` is the library route, `x.softmax(axis=1)`.
"""

import numpy as np
from kbench import setup

from krn import Matrix, T, kernel, math, tensor
from krn.la.lines import normalize_rows, quotient, total

ACC = T.f32


@kernel
def softmax_rows[E: T.fp, A: T.fp](x: Matrix[E], y: Matrix[E], acc: type[A]) -> None:
    normalize_rows(x, y, acc, center=math.amax, by=math.exp, reduce=total, then=quotient)


@setup
def check(data, bench, device):
    (x,) = data.inputs
    y = tensor(np.zeros(x.shape, x.dtype), device=device)
    bench(softmax_rows[device])(tensor(x, device=device), y, acc=ACC)
    data.check(y.numpy())
