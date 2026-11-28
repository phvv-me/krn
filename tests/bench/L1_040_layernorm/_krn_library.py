"""KernelBench level 1, problem 40 in krn: LayerNorm over the three trailing axes, as the library call `normalize` with
`center=math.mean` and `scale=partial(math.rms, eps=1e-5)` on a device tensor. The written kernel is in `_krn.py`."""

from functools import partial

from kbench import setup

import krn
from krn import math
from krn.la import normalize


@setup
def check(data, bench, device):
    (x,) = data.inputs
    held = krn.tensor(x, device=device)
    data.check(bench(normalize)(held, 3, center=math.mean, scale=partial(math.rms, eps=1e-5)).numpy())
