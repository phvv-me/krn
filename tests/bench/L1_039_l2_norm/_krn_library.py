"""KernelBench level 1, problem 39 in krn: each row over its Euclidean norm, as the library call `normalize` with
`scale=norm` on a device tensor. The written kernels are in `_krn.py`."""

from kbench import setup

import krn
from krn.la import norm, normalize


@setup
def check(data, bench, device):
    (x,) = data.inputs
    data.check(bench(normalize)(krn.tensor(x, device=device), scale=norm).numpy())
