"""KernelBench level 1, the normalizations in krn as the library call `krn.la.normalize` on a device tensor: the
center and the scale are its arguments, and the lines are a view of the tensor. `normalize` takes lines along trailing
axes, so the kinds over other axes (batch, RMS over the features) have the written kernels of `_krn.py` alone."""

from functools import partial
from math import prod

import pytest
from kbench import setup

import krn
from krn import math
from krn.la import norm, normalize, origin


@setup
def check(data, bench, device):
    (x,) = data.inputs
    params = data.params
    axes, groups = params.get("axes", []), params.get("groups", 0)
    if not groups and axes != list(range(x.ndim - len(axes), x.ndim)):
        pytest.skip(f"unsupported: krn.la.normalize takes lines along trailing axes, not axes {axes}")
    rows = x.shape[0] * groups if groups else prod(x.shape[: x.ndim - len(axes)])
    if params.get("p", 2) == 1:
        scale = math.mean_abs
    elif params.get("mean", True):
        scale = partial(math.rms, eps=params.get("eps", 0.0))
    else:
        scale = norm
    lines = krn.tensor(x, device=device).reshape(rows, -1)
    center = math.mean if params.get("center") else origin
    data.check(bench(normalize)(lines, center=center, scale=scale).numpy().reshape(x.shape))
