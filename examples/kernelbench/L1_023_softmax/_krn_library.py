"""KernelBench level 1, problem 23 in krn: the softmax of each row, as the host call `x.softmax(axis=1)` on a device
tensor. The written two-pass kernel is in `_krn.py`."""

from kbench import setup

import krn


def softmax(x):
    return x.softmax(axis=1)


@setup
def check(data, bench, device):
    (x,) = data.inputs
    data.check(bench(softmax)(krn.tensor(x, device=device)).numpy())
