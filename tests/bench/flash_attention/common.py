import numpy as np

from tests.bench.common.py.block_operands import prepare_inputs


def reference(q, k, v, *, rows=slice(None)):
    """Independent float64 softmax in bounded key blocks, over every key for each checked query."""
    query = q[rows].transpose(1, 2, 0, 3).astype(np.float64)
    high = np.full((*query.shape[:-1], 1), -np.inf)
    total = np.zeros_like(high)
    result = np.zeros((*query.shape[:-1], v.shape[-1]))
    for start in range(0, len(k), 512):
        keys = k[start : start + 512].astype(np.float64).transpose(1, 2, 3, 0)
        values = v[start : start + 512].astype(np.float64).transpose(1, 2, 0, 3)
        scores = (query @ keys) / np.sqrt(query.shape[-1])
        peak = np.maximum(high, scores.max(axis=-1, keepdims=True))
        previous = np.exp(high - peak)
        weights = np.exp(scores - peak)
        result = result * previous + weights @ values
        total = total * previous + weights.sum(axis=-1, keepdims=True)
        high = peak
    return (result / total).transpose(2, 0, 1, 3)


def prepare(dtype, inputs):
    operands = tuple(np.ascontiguousarray(x.transpose(1, 2, 0, 3)) for x in inputs)
    decoded, packed, moved = prepare_inputs(dtype, operands, operands[0].size)
    return tuple(x.transpose(2, 0, 1, 3) for x in decoded), packed, moved + 8 * sum(x.size for x in operands)
