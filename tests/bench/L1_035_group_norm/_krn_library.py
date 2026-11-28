"""KernelBench level 1, problem 35 in krn: group normalization of 8 groups, as the library call `normalize` over each
group, a view of 8 lines a sample, with `center=math.mean` and `scale=partial(math.rms, eps=1e-5)` on a device tensor.
The written kernels are in `_krn.py`."""

from functools import partial

from kbench import setup

import krn
from krn import math
from krn.la import normalize


@setup
def check(data, bench, device):
    (x,) = data.inputs
    held = krn.tensor(x, device=device)
    groups = held.reshape(x.shape[0] * 8, -1)  # each sample's channels in 8 groups, one line each
    data.check(bench(normalize)(groups, center=math.mean, scale=partial(math.rms, eps=1e-5)).numpy().reshape(x.shape))
