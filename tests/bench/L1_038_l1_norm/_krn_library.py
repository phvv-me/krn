"""KernelBench level 1, problem 38 in krn: each row over the mean magnitude of its values, as the library call
`normalize` with `scale=math.mean_abs` on a device tensor. The written kernels are in `_krn.py`."""

from kbench import setup

import krn
from krn import math
from krn.la import normalize


@setup
def check(data, bench, device):
    (x,) = data.inputs
    data.check(bench(normalize)(krn.tensor(x, device=device), scale=math.mean_abs).numpy())
