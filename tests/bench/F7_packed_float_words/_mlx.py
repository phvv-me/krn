"""Feature folder F7 (float words) in MLX: each 32-bit word copied as two float16 lanes and as two bfloat16 lanes. MLX
has no packed types, so each copy is an integer copy of the words viewed as the lane type, which keeps every bit. The
copies are read back as words on the host."""

import mlx.core as mx
import numpy as np
from kbench import setup


def copy_words(words: mx.array) -> tuple[mx.array, mx.array]:
    out = (words + 0).view(mx.float16), (words + 0).view(mx.bfloat16)
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    (codes,) = data.inputs
    partners = (codes.astype(np.uint32) * 40503) & 0xFFFF
    words = mx.array((codes.astype(np.uint32) | (partners << 16)).view(np.int32))
    copies = bench(copy_words)(words)
    data.check(np.stack([np.array(copy.view(mx.uint32)) for copy in copies], axis=1).astype(np.float64))
