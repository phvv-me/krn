"""Correctness folder N5 in NumPy: the float32 sine, np.sin of float32 inputs, checked against the float64 reference of
common.py within the folder's manifest tolerance."""

import numpy as np
from kbench import setup


@setup
def check(data):
    (x,) = data.inputs
    data.check(np.sin(x).astype(np.float64))
