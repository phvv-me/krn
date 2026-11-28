"""Correctness folder N3 in NumPy: float32 row sums accumulated in float32, then checked against the float64 sums of
common.py on every row. NumPy's pairwise order is one order of many; the bound allows them all."""

import numpy as np
from kbench import setup


@setup
def check(data):
    (x,) = data.inputs
    data.check(x.sum(axis=1, keepdims=True, dtype=np.float32).astype(np.float64))
