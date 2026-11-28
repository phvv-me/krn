"""Feature folder S3 in MLX: the product of a 2:4-pruned A with a dense B, in float16. MLX has no semi-structured sparse
matmul, so its plain idiom stands in: A is pruned outside the timed call (each group of four keeps its two largest
magnitudes, ties to the earlier entry, as the reference does) and the timed call is the dense float16 product."""

import mlx.core as mx
import numpy as np
from kbench import setup


def _prune_2_4(a: np.ndarray) -> np.ndarray:
    groups = a.reshape(a.shape[0], -1, 4)
    order = np.argsort(-np.abs(groups), axis=2, kind="stable")[:, :, :2]
    mask = np.zeros(groups.shape, dtype=bool)
    np.put_along_axis(mask, order, True, axis=2)
    return np.where(mask, groups, 0).reshape(a.shape)


def matmul(a: mx.array, b: mx.array) -> mx.array:
    out = a @ b
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    a, b = (array.astype(np.float16) for array in data.inputs)
    data.check(np.array(bench(matmul)(mx.array(_prune_2_4(a)), mx.array(b))).astype(np.float32))
