"""KernelBench level 1, the normalizations in krn as the library call `krn.la.normalize` on a device tensor: the axes
of a line, the center and the scale are its arguments. A group is a line of a (batch, groups, rest) view."""

from functools import partial

from kbench import setup

import krn
from krn import math
from krn.la import norm, normalize, origin


@setup
def check(data, bench, device):
    (x,) = data.inputs
    params = data.params
    if params.get("p", 2) == 1:
        scale = math.mean_abs
    elif params.get("mean", True):
        scale = partial(math.rms, eps=params.get("eps", 0.0))
    else:
        scale = norm
    groups = params.get("groups", 0)
    held = krn.tensor(x.reshape(x.shape[0], groups, -1) if groups else x, device=device)
    center = math.mean if params.get("center") else origin
    out = bench(normalize)(held, [2] if groups else params["axes"], center=center, scale=scale)
    data.check(out.numpy().reshape(x.shape))
