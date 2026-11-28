"""Correctness folder R1 in NumPy: the inclusive and exclusive cumulative sums of the int32 values with np.cumsum, whose
partial sums wrap, checked against the Python sums of common.py on every element."""

import numpy as np
from kbench import setup

MULTIPLIER = np.uint64(2654435761)


@setup
def check(data):
    (codes,) = data.inputs
    values = ((codes.astype(np.uint64) * MULTIPLIER) & np.uint64(0xFFFFFFFF)).astype(np.uint32).view(np.int32)
    inclusive = np.cumsum(values, dtype=np.int32)
    exclusive = inclusive - values
    data.check(np.stack([inclusive, exclusive], axis=1).astype(np.float64))
