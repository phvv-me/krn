"""KernelBench level 1, problem 89 in krn: the cumulative sum along dimension 1, as the host call `x.cumsum(axis=1)` on
a device tensor. An input of under 2 bytes sums into float32, since its running sum outgrows its own type, as the other
languages' versions return it. The written block-scan kernel is in `_krn.py`."""

from kbench import setup

import krn
from krn import T


def _cumsum(x, dtype):
    return x.cumsum(axis=1, dtype=dtype)


@setup
def check(data, bench, device):
    (x,) = data.inputs
    dtype = T.f32 if x.dtype.itemsize < 2 else None
    data.check(bench(_cumsum)(krn.tensor(x, device=device), dtype).numpy())
