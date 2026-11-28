"""Feature folder F7 (quads) in MLX: each 32-bit word unpacked into its four 8-bit lanes, read unsigned and two's
complement, and packed back. MLX has no u8x4 or i8x4 type, so the narrowing cast to int8 of the word shifted right by
8k stands in for the unpack of lane k, in int64 so every word stays exact."""

import mlx.core as mx
import numpy as np
from kbench import setup


def _pack(lanes: list[mx.array]) -> mx.array:
    return sum(((lane & 0xFF) << (8 * k) for k, lane in enumerate(lanes)), mx.zeros_like(lanes[0]))


@mx.compile
def _unpack(words: mx.array) -> mx.array:
    signed = [(words >> (8 * k)).astype(mx.int8).astype(mx.int64) for k in range(4)]
    unsigned = [lane & 0xFF for lane in signed]
    return mx.stack([*unsigned, _pack(unsigned), *signed, _pack(signed)], axis=1)


def unpack(words: mx.array) -> mx.array:
    out = _unpack(words)
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    (codes,) = data.inputs
    words = mx.array((codes.astype(np.uint32) | ((codes ^ 0xFFFF).astype(np.uint32) << 16)).view(np.int32))
    data.check(np.array(bench(unpack)(words)))
