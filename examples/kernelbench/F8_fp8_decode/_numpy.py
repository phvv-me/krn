"""Correctness folder F8 in NumPy: each input code viewed as each family's ml_dtypes type and widened to float32,
checked against the closed form of common.py on every code."""

import ml_dtypes
import numpy as np
from kbench import setup

TYPES = (ml_dtypes.float8_e4m3fn, ml_dtypes.float8_e4m3fnuz, ml_dtypes.float8_e5m2, ml_dtypes.float8_e5m2fnuz)


@setup
def check(data):
    (codes,) = data.inputs
    decoded = np.stack([codes.view(kind).astype(np.float32) for kind in TYPES], axis=1)
    data.check(decoded)
