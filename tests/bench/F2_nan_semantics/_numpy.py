"""Correctness folder F2 in NumPy: the float16 patterns viewed as float16, widened to float64, with np.abs and
np.negative, checked against the closed form of common.py on every pattern."""

import numpy as np
from kbench import setup


@setup
def check(data):
    (codes,) = data.inputs
    values = codes.view(np.float16)
    data.check(np.stack([values, np.abs(values), np.negative(values)], axis=1).astype(np.float64))
