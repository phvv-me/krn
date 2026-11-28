"""KernelBench level 1, problem 24 in krn, the family route: the log softmax of each row is `normalize_rows` called with
the row maximum as its center, `exp` as its map, a sum as its reduction, and each moved value less the log of that sum
as what it writes. It is the softmax's kernel with another `then`.
"""

from kbench import setup

import krn
from krn import Matrix, T, kernel, math
from krn.la.lines import minus_log, normalize_rows, total

ACC = T.f32


@kernel
def log_softmax_rows[E: T.fp, A: T.fp](x: Matrix[E], y: Matrix[E], acc: type[A]) -> None:
    normalize_rows(x, y, acc, center=math.amax, by=math.exp, reduce=total, then=minus_log)


@setup
def check(data, bench, device):
    (x,) = data.inputs
    held = krn.tensor(x, device=device)
    y = krn.empty(held.shape, dtype=held.dtype, device=device)
    bench(log_softmax_rows[device])(held, y, acc=ACC)
    data.check(y.numpy())
