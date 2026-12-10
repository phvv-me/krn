"""KernelBench level 1, the reductions over dimension 1, in float64, which holds every float32 exactly."""

import numpy as np


def reference(x: np.ndarray, op: str) -> np.ndarray:
    return getattr(np, op)(x.astype(np.float64), axis=1)


def prepare(dtype, inputs, *, op):
    from tests.bench.common.py.block_operands import prepare_decoded

    (x,) = inputs
    count = x.shape[0] * x.shape[2]
    decoded, operands, moved = prepare_decoded(dtype, inputs, count)
    return decoded, operands, moved + (4 * count if op in ("argmax", "argmin") else 0)
