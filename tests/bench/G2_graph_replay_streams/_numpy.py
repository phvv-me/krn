"""Correctness folder G2 in NumPy: the chain computed in float32, each operation rounded, then checked against the
float64 reference of common.py within the folder's bound."""

import numpy as np
from kbench import setup


@setup
def check(data):
    (x,) = data.inputs
    affine = np.float32(2.0) * x + np.float32(1.0)
    data.check((affine * affine).astype(np.float64))
