"""MLX arrays of the benchmark's number types: what every MLX version shares, as `kbench.tensors` is for torch. Only
those versions import this module.

MLX reads and writes NumPy arrays through the buffer protocol, which has no bfloat16 format, so bfloat16 moves by bit
pattern as uint16; every other type moves as it is."""

import ml_dtypes
import mlx.core as mx
import numpy as np


def hold(a: np.ndarray) -> mx.array:
    """The array `a`, of any shape, as an MLX array of its shape and dtype; bfloat16 crosses as bits."""
    if a.dtype == ml_dtypes.bfloat16:
        return mx.array(a.view(np.uint16)).view(mx.bfloat16)
    return mx.array(a)


def to_numpy(m: mx.array) -> np.ndarray:
    """The MLX array `m`, of any shape, as a NumPy array of its shape and dtype; bfloat16 crosses as bits."""
    if m.dtype == mx.bfloat16:
        return np.array(m.view(mx.uint16)).view(ml_dtypes.bfloat16)
    return np.array(m)
