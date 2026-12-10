"""Correctness folder N3: the exact sum of each row, in float64, with no library.

The inputs are float32 values, which are exact in float64, so the float64 sum of a row is the true sum up to the float64
rounding of 40 terms, far below the float32 bound the check allows. The reference has one row per input row, shape
(rows, 1), float64.
"""

import numpy as np


def reference(x: np.ndarray) -> np.ndarray:
    """The float64 sum of each row, kept as a column."""
    return x.astype(np.float64).sum(axis=1, keepdims=True)


def prepare(dtype, inputs):
    from tests.bench.common.py.block_operands import prepare_decoded

    return prepare_decoded(dtype, inputs, inputs[0].shape[0])
