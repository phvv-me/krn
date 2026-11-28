"""Correctness folder F1 (integers) in NumPy: the patterns narrowed to int8 by astype (low bits), and read as int16 and
cast to float16 by astype, which rounds to nearest, ties to even. Checked against common.py's exact integers."""

import numpy as np
from kbench import setup


@setup
def check(data):
    (codes,) = data.inputs
    narrowed = codes.astype(np.int8)
    rounded = codes.view(np.int16).astype(np.float16)
    data.check(np.stack([narrowed, rounded], axis=1).astype(np.float64))
