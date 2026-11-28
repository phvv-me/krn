"""Correctness folder F5 (division) in NumPy: the int8 operands in int64, floor division and remainder (NumPy's `//` and
`%` are Python's floor semantics). A refused pattern (a zero divisor, or the signed minimum over -1) is NaN."""

import numpy as np
from kbench import setup


@setup
def check(data):
    (codes,) = data.inputs
    pairs = codes.view(np.uint8).reshape(-1, 2)
    a = np.ascontiguousarray(pairs[:, 1]).view(np.int8).astype(np.int64)
    b = np.ascontiguousarray(pairs[:, 0]).view(np.int8).astype(np.int64)
    refused = (b == 0) | ((a == -128) & (b == -1))
    divisor = np.where(refused, 1, b)
    out = np.stack([np.where(refused, np.nan, a // divisor), np.where(refused, np.nan, a % divisor)], axis=1)
    data.check(out.astype(np.float64))
