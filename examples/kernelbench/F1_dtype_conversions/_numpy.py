"""Correctness folder F1 in NumPy: the patterns viewed as float16 and as bfloat16 (ml_dtypes), widened to float64, and
the float16 values narrowed to bfloat16 by ml_dtypes' round to nearest even. Checked against common.py's rationals."""

import ml_dtypes
import numpy as np
from kbench import setup


@setup
def check(data):
    (codes,) = data.inputs
    half = codes.view(np.float16)
    narrowed = half.astype(ml_dtypes.bfloat16).astype(np.float64)
    data.check(np.stack([half.astype(np.float64), narrowed, codes.view(ml_dtypes.bfloat16).astype(np.float64)], axis=1))
