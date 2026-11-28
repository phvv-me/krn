"""Correctness folder N4 in NumPy: the float32 reciprocal square root, 1 / sqrt(x) rounded to float32, checked against
the float64 reference of common.py within the folder's manifest tolerance."""

import numpy as np
from kbench import setup


@setup
def check(data):
    (x,) = data.inputs
    data.check((np.float32(1.0) / np.sqrt(x)).astype(np.float64))
