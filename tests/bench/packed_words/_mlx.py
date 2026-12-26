"""The lanes of packed words in MLX, which has no packed types: the narrowing cast of the word shifted right by a lane's
bits stands in for the unpack of that lane, in int64 so every word stays exact, and an integer copy of the words viewed
as the lane type, which keeps every bit, for the copy of a float word."""

from functools import partial

import mlx.core as mx
import numpy as np
from kbench import setup

from tests.bench.packed_words.common import LANES, words_of

NARROW = {4: mx.int8, 2: mx.int16}


def _pack(lanes: list[mx.array], bits: int) -> mx.array:
    return sum(((lane & ((1 << bits) - 1)) << (bits * k) for k, lane in enumerate(lanes)), mx.zeros_like(lanes[0]))


def _unpack(count: int, words: mx.array) -> mx.array:
    bits = 32 // count
    signed = [(words >> (bits * k)).astype(NARROW[count]).astype(mx.int64) for k in range(count)]
    unsigned = [lane & ((1 << bits) - 1) for lane in signed]
    return mx.stack([*unsigned, _pack(unsigned, bits), *signed, _pack(signed, bits)], axis=1)


def copy_words(words: mx.array) -> tuple[mx.array, mx.array]:
    out = (words + 0).view(mx.float16), (words + 0).view(mx.bfloat16)
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    (codes,), kind = data.inputs, data.params["kind"]
    words = mx.array(words_of(codes, kind).view(np.int32))
    if kind == "floats":
        copies = bench(copy_words)(words)
        data.check(np.stack([np.array(copy.view(mx.uint32)) for copy in copies], axis=1).astype(np.float64))
        return
    compiled = mx.compile(partial(_unpack, LANES[kind]))

    def unpack(held: mx.array) -> mx.array:
        out = compiled(held)
        mx.async_eval(out)
        return out

    data.check(np.array(bench(unpack)(words)))
