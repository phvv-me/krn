"""KernelBench level 1, problem 24 in krn: the log softmax of each row, as the library call `log_softmax` on a device
tensor. The written kernel is in `_krn.py`."""

from kbench import setup

import krn
from krn.la import log_softmax


@setup
def check(data, bench, device):
    (x,) = data.inputs
    data.check(bench(log_softmax)(krn.tensor(x, device=device)).numpy())
