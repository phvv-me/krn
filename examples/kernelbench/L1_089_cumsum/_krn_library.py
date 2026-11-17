"""KernelBench level 1, problem 89 in krn: the cumulative sum along dimension 1, as the host call `x.cumsum(axis=1)` on
a device tensor. The written block-scan kernel is in `_krn.py`."""

from kbench import setup

import krn


def cumsum(x):
    return x.cumsum(axis=1)


@setup
def check(data, bench, device):
    (x,) = data.inputs
    data.check(bench(cumsum)(krn.tensor(x, device=device)).numpy())
