"""Correctness folder R1 in krn: the inclusive and exclusive cumulative sums of the int32 values with `Tensor.cumsum`,
the public device scan, checked on every element against the Python sums of common.py."""

import numpy as np
from kbench import setup

import krn

MULTIPLIER = np.uint64(2654435761)


@setup
def check(data, device):
    (codes,) = data.inputs
    values = ((codes.astype(np.uint64) * MULTIPLIER) & np.uint64(0xFFFFFFFF)).astype(np.uint32).view(np.int32)
    x = krn.tensor(values, device=device)
    inclusive = x.cumsum(axis=0).numpy()
    exclusive = x.cumsum(axis=0, exclusive=True).numpy()
    data.check(np.stack([inclusive, exclusive], axis=1).astype(np.float64))
