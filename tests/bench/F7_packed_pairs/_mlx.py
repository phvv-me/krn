"""Feature folder F7 (pairs) in MLX: each 32-bit word unpacked into its two 16-bit lanes, read unsigned and two's
complement, and packed back. MLX has no u16x2 or i16x2 type, so the narrowing cast to int16 of the word and of the
word shifted right by 16 stands in for the unpack, in int64 so every word stays exact."""

import mlx.core as mx
import numpy as np
from kbench import setup


@mx.compile
def _unpack(words: mx.array) -> mx.array:
    s0, s1 = words.astype(mx.int16).astype(mx.int64), (words >> 16).astype(mx.int16).astype(mx.int64)
    u0, u1 = s0 & 0xFFFF, s1 & 0xFFFF
    return mx.stack([u0, u1, (u1 << 16) | u0, s0, s1, ((s1 & 0xFFFF) << 16) | (s0 & 0xFFFF)], axis=1)


def unpack(words: mx.array) -> mx.array:
    out = _unpack(words)
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    (codes,) = data.inputs
    partners = (codes.astype(np.uint32) * 40503) & 0xFFFF
    words = mx.array((codes.astype(np.uint32) | (partners << 16)).view(np.int32))
    data.check(np.array(bench(unpack)(words)))
