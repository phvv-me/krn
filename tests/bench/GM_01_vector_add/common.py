"""GPU MODE problem 1, VectorAdd: a + b, computed in float64."""

import numpy as np


def reference(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a + b in float64: exact for float32 operands up to one rounding of the sum."""
    return a.astype(np.float64) + b.astype(np.float64)


def prepare(dtype: str, inputs: tuple[np.ndarray, ...]):
    from tests.bench.common.py.block_operands import prepare_inputs

    return prepare_inputs(dtype, inputs, inputs[0].size)
