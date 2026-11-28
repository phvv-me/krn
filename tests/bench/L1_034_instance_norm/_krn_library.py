"""KernelBench level 1, problem 34 in krn: instance normalization over the two spatial axes, as the library call
`normalize` over the 2 trailing axes with `center=math.mean` and `scale=partial(math.rms, eps=1e-5)` on a device
tensor. The written kernels are in `_krn.py`."""

from functools import partial

from kbench import setup

import krn
from krn import math
from krn.la import normalize


@setup
def check(data, bench, device):
    (x,) = data.inputs
    held = krn.tensor(x, device=device)
    data.check(bench(normalize)(held, 2, center=math.mean, scale=partial(math.rms, eps=1e-5)).numpy())
