"""Feature folder P1 in MLX: ten rounds of Philox4x32 on four counter words and two key words, written out on int64
arrays: each word is held below 2^32, and the 64-bit product keeps its bit pattern when it wraps, so its high word is
(p >> 32) & M32 and its low word p & M32. The counters and keys are built on the host, as the krn version builds
them."""

import mlx.core as mx
import numpy as np
from kbench import setup

MASK = 0xFFFFFFFF
M0, M1 = 0xD2511F53, 0xCD9E8D57
W0, W1 = 0x9E3779B9, 0xBB67AE85
MAPS = ((0x9E3779B9, 0x243F6A88), (0x85EBCA6B, 0x13198A2E), (0xC2B2AE35, 0x03707344), (0x27D4EB2F, 0x165667B1))


@mx.compile
def _philox(*words: mx.array) -> mx.array:
    c0, c1, c2, c3, k0, k1 = words
    for round_index in range(10):
        if round_index:
            k0, k1 = (k0 + W0) & MASK, (k1 + W1) & MASK
        product0, product1 = c0 * M0, c2 * M1
        c0, c1, c2, c3 = (
            ((product1 >> 32) & MASK) ^ c1 ^ k0,
            product1 & MASK,
            ((product0 >> 32) & MASK) ^ c3 ^ k1,
            product0 & MASK,
        )
    return mx.stack([c0, c1, c2, c3], axis=1)


def philox(*words: mx.array) -> mx.array:
    out = _philox(*words)
    mx.async_eval(out)
    return out


@setup
def check(data, bench):
    (codes,) = data.inputs
    k = codes.astype(np.uint32)
    counter = [k * np.uint32(a) + np.uint32(b) for a, b in MAPS]
    key = [(k ^ np.uint32(0xA4093822)) * np.uint32(0x9E3779B1), (k + np.uint32(0x299F31D0)) * np.uint32(0x85EBCA77)]
    words = [mx.array(word.astype(np.int64)) for word in (*counter, *key)]
    data.check(np.array(bench(philox)(*words)).astype(np.float64))
