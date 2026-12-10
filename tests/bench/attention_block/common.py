import numpy as np

from tests.bench.common.py.block_operands import prepare_decoded

HEAD_WIDTH = 128


def prepare(dtype, inputs, *, causal):
    return prepare_decoded(dtype, inputs, inputs[0].size)


def reference(x, qkv, out, *, causal, rows=slice(None)):
    """Project in FP64 and round both intermediates to the input dtype. Check every key of each requested query."""
    tokens, hidden = x.shape
    if qkv.shape != (hidden, 3, hidden):
        raise ValueError("attention needs three projection matrices of the model width")
    indices = np.arange(tokens)[rows]
    # Keep only one head's projected keys and values resident in the oracle.
    attended = np.empty((len(indices), hidden), dtype=x.dtype)
    selected = x[indices].astype(np.float64)
    for first in range(0, hidden, HEAD_WIDTH):
        features = slice(first, first + HEAD_WIDTH)
        q, k, v = (
            (left @ qkv[:, i, features].astype(np.float64)).astype(x.dtype).astype(np.float64)
            for i, left in enumerate((selected, x, x))
        )
        scores = (q @ k.T) * HEAD_WIDTH**-0.5
        if causal:
            scores[np.arange(tokens)[None, :] > indices[:, None]] = -np.inf
        weights = np.exp(scores - scores.max(axis=1, keepdims=True))
        attended[:, features] = (weights / weights.sum(axis=1, keepdims=True)) @ v
    return attended.astype(np.float64) @ out.astype(np.float64)
