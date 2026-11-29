"""GPU MODE problem 2 in krn: the inclusive prefix sum as the host call `x.cumsum()` on a device vector, the row scan
of `krn.lib.tensor_scan` over one row: each chunk's total in one launch, then each chunk scanned after the totals
before it in a second."""

from kbench import setup

import krn


def prefix_sum(x):
    return x.cumsum(axis=0)


@setup
def check(data, bench, device):
    (x,) = data.inputs
    data.check(bench(prefix_sum)(krn.tensor(x, device=device)).numpy())
