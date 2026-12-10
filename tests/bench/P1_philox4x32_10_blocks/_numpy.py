"""Correctness folder P1 in NumPy: Philox-4x32-10 on whole uint32 vectors, the 64-bit products keeping their high and
low words, checked on every block against the Python integers of common.py."""

import numpy as np
from kbench import setup

MASK = np.uint64(0xFFFFFFFF)
M0, M1 = np.uint64(0xD2511F53), np.uint64(0xCD9E8D57)
W0, W1 = np.uint32(0x9E3779B9), np.uint32(0xBB67AE85)
MAPS = ((0x9E3779B9, 0x243F6A88), (0x85EBCA6B, 0x13198A2E), (0xC2B2AE35, 0x03707344), (0x27D4EB2F, 0x165667B1))


def blocks(codes: np.ndarray) -> tuple[tuple[np.ndarray, ...], tuple[np.ndarray, np.ndarray]]:
    k = codes.astype(np.uint32)
    counter = tuple(k * np.uint32(a) + np.uint32(b) for a, b in MAPS)
    key = (
        (k ^ np.uint32(0xA4093822)) * np.uint32(0x9E3779B1),
        (k + np.uint32(0x299F31D0)) * np.uint32(0x85EBCA77),
    )
    return counter, key


def philox(counter: tuple[np.ndarray, ...], key: tuple[np.ndarray, np.ndarray]) -> tuple[np.ndarray, ...]:
    c0, c1, c2, c3 = counter
    k0, k1 = key
    for round_index in range(10):
        if round_index:
            k0, k1 = k0 + W0, k1 + W1
        product0 = c0.astype(np.uint64) * M0
        product1 = c2.astype(np.uint64) * M1
        c0, c1, c2, c3 = (
            ((product1 >> np.uint64(32)) ^ c1 ^ k0).astype(np.uint32),
            (product1 & MASK).astype(np.uint32),
            ((product0 >> np.uint64(32)) ^ c3 ^ k1).astype(np.uint32),
            (product0 & MASK).astype(np.uint32),
        )
    return c0, c1, c2, c3


@setup
def check(data, bench):
    (codes,) = data.inputs
    counter, key = blocks(codes)
    data.check(np.stack(bench(philox)(counter, key), axis=1).astype(np.float64))
