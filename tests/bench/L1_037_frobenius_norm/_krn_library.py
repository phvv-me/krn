"""KernelBench level 1, problem 37 in krn: the tensor over its Frobenius norm, as the library call `normalize` of the
whole tensor as one line with `scale=norm` on a device tensor. The written kernels are in `_krn.py`."""

from kbench import setup

import krn
from krn.la import norm, normalize


@setup
def check(data, bench, device):
    (x,) = data.inputs
    whole = krn.tensor(x, device=device).reshape(1, -1)  # every value one line
    data.check(bench(normalize)(whole, scale=norm).numpy().reshape(x.shape))
