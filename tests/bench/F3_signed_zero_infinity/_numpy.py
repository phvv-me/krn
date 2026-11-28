"""Correctness folder F3 in NumPy: the float16 patterns widened to float32 (exact), then np.copysign(1, x),
np.signbit(x), x == 0 and isnan(x). The sign columns of a NaN are unspecified, so they are NaN, as in common.py."""

import numpy as np
from kbench import setup


@setup
def check(data):
    (codes,) = data.inputs
    values = codes.view(np.float16).astype(np.float32)
    nan = np.isnan(values)
    unit = np.where(nan, np.nan, np.copysign(np.float32(1), values))
    negative = np.where(nan, np.nan, np.signbit(values).astype(np.float64))
    data.check(np.stack([unit, negative, values == 0, nan], axis=1).astype(np.float64))
