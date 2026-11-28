"""KernelBench level 1, problem 23 in krn: the softmax of each row, as the library call `softmax` on a device tensor.
The written kernel is in `_krn.py`."""

from kbench import setup

import krn
from krn.la import softmax


@setup
def check(data, bench, device):
    (x,) = data.inputs
    data.check(bench(softmax)(krn.tensor(x, device=device)).numpy())
