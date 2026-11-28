"""Correctness folder F4 in NumPy: the subnormal patterns viewed as float32, copied and multiplied by two. NumPy keeps
subnormals, so this is exact. Checked against the closed form of common.py on every pattern of both signs."""

import numpy as np
from kbench import setup


@setup
def check(data):
    positive, negative = data.inputs
    columns = []
    for codes in (positive, negative):
        values = codes.view(np.float32)
        columns += [values.copy(), values * np.float32(2.0)]
    data.check(np.stack([column.astype(np.float64) for column in columns], axis=1))
