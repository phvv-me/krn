"""The reductions of a tensor over dimension 1, or of a `whole` vector, in float64, which holds a float32 exactly."""

import numpy as np

from tests.bench.common.py.block_operands import prepare_decoded


def reference(x: np.ndarray, op: str, whole: bool = False, keepdims: bool = False) -> np.ndarray:
    wide = x.astype(np.float64)
    return getattr(np, op)(wide.reshape(1, -1) if whole else wide, axis=1, keepdims=keepdims)


def prepare(dtype, inputs, *, op, whole=False, keepdims=False):
    (x,) = inputs
    count = 1 if whole else x.shape[0] * x.shape[2]
    decoded, operands, moved = prepare_decoded(dtype, inputs, count)
    return decoded, operands, moved + (4 * count if op in ("argmax", "argmin") else 0)
