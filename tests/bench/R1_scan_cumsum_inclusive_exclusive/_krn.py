"""Correctness folder R1 in krn: the inclusive and exclusive cumulative sums of the int32 values with `Tensor.cumsum`,
the public device scan, checked on every element against the Python sums of common.py."""

import numpy as np
from kbench import setup

import krn

MULTIPLIER = np.uint64(2654435761)


def _cumsums(x):
    return x.cumsum(axis=0), x.cumsum(axis=0, exclusive=True)


@setup
def check(data, bench, device):
    (codes,) = data.inputs
    values = ((codes.astype(np.uint64) * MULTIPLIER) & np.uint64(0xFFFFFFFF)).astype(np.uint32).view(np.int32)
    inclusive, exclusive = bench(_cumsums)(krn.tensor(values, device=device))
    data.check(np.stack([inclusive.numpy(), exclusive.numpy()], axis=1).astype(np.float64))
