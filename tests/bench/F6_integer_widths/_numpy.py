"""Correctness folder F6 in NumPy: each byte's low bits as ml_dtypes int4, uint4, int2 and uint2, and as int8 and uint8,
widened to float64. Checked against the two's complement readings of common.py on every byte."""

import ml_dtypes
import numpy as np
from kbench import setup


@setup
def check(data):
    (codes,) = data.inputs
    columns = [
        codes.view(np.int8),
        codes,
        (codes & 0xF).astype(ml_dtypes.int4),
        (codes & 0xF).astype(ml_dtypes.uint4),
        (codes & 0x3).astype(ml_dtypes.int2),
        (codes & 0x3).astype(ml_dtypes.uint2),
    ]
    data.check(np.stack([np.asarray(column).astype(np.float64) for column in columns], axis=1))
