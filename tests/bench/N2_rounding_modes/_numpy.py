"""Correctness folder N2 in NumPy: the float16 patterns widened to float64, with floor, ceil, trunc, np.round (ties to
even) and the half-away form sign(x) * floor(|x| + 1/2), exact here since |x| + 1/2 is exact in float64 for every
float16 value. Checked against the rationals of common.py on every pattern."""

import numpy as np
from kbench import setup


@setup
def check(data):
    (codes,) = data.inputs
    x = codes.view(np.float16).astype(np.float64)
    away = np.sign(x) * np.floor(np.abs(x) + 0.5)
    data.check(np.stack([np.floor(x), np.ceil(x), np.trunc(x), np.round(x), away], axis=1))
