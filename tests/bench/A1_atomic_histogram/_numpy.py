"""Correctness folder A1 in NumPy: the histogram of the low bytes by bincount, repeated for each bin type. Checked
against the exact counts of common.py on every bin."""

import numpy as np
from kbench import setup


@setup
def check(data):
    (codes,) = data.inputs
    counts = np.bincount(codes & 0xFF, minlength=256).astype(np.float64)
    data.check(np.stack([counts, counts, counts], axis=1))
