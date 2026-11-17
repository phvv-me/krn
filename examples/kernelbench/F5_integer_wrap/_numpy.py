"""Correctness folder F5 in NumPy: each pattern's bytes read as two int8 operands, with the int8 operators, which
wrap, checked against the wrapped Python integers of common.py on every pair."""

import numpy as np
from kbench import setup


@setup
def check(data):
    (codes,) = data.inputs
    pairs = codes.view(np.uint8).reshape(-1, 2)
    a = np.ascontiguousarray(pairs[:, 1]).view(np.int8)
    b = np.ascontiguousarray(pairs[:, 0]).view(np.int8)
    with np.errstate(over="ignore"):
        columns = [a + b, a - b, a * b]
    data.check(np.stack(columns, axis=1).astype(np.float64))
