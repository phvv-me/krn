"""Correctness folder C2 (block hand-off): the inclusive scan of each block's values, in int64 NumPy arithmetic.

The integer parts of the inputs are summed in order along each block, which is the serial scan that the shared-memory
steps must reproduce exactly. Blocks are independent, so the reference is one cumulative sum per row.
"""

import numpy as np

from tests.bench.common.py.same_size_inputs import prepare as prepare


def reference(values: np.ndarray) -> np.ndarray:
    """The inclusive scan along each block's row, flattened, as int64."""
    return np.cumsum(np.floor(values).astype(np.int64), axis=1).reshape(-1)
