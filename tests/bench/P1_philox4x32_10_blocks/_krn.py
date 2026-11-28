"""Correctness folder P1 in krn: Philox-4x32-10 of each counter block, one item per block, with `krn.rng.philox4x32`
giving each of the four words, checked on every block against the Python integers of common.py."""

import numpy as np
from kbench import setup

import krn
from krn import Vector, items, kernel, rng
from krn import types as T

MAPS = ((0x9E3779B9, 0x243F6A88), (0x85EBCA6B, 0x13198A2E), (0xC2B2AE35, 0x03707344), (0x27D4EB2F, 0x165667B1))


@kernel
def philox_words(
    c0: Vector[T.u32],
    c1: Vector[T.u32],
    c2: Vector[T.u32],
    c3: Vector[T.u32],
    k0: Vector[T.u32],
    k1: Vector[T.u32],
    w0: Vector[T.u32],
    w1: Vector[T.u32],
    w2: Vector[T.u32],
    w3: Vector[T.u32],
) -> None:
    for i in items(c0.shape[0]):
        w0[i] = rng.philox4x32(c0[i], c1[i], c2[i], c3[i], k0[i], k1[i], 0)
        w1[i] = rng.philox4x32(c0[i], c1[i], c2[i], c3[i], k0[i], k1[i], 1)
        w2[i] = rng.philox4x32(c0[i], c1[i], c2[i], c3[i], k0[i], k1[i], 2)
        w3[i] = rng.philox4x32(c0[i], c1[i], c2[i], c3[i], k0[i], k1[i], 3)


@setup
def check(data, bench, device):
    (codes,) = data.inputs
    k = codes.astype(np.uint32)
    counter = [np.ascontiguousarray(k * np.uint32(a) + np.uint32(b)) for a, b in MAPS]
    key = [
        np.ascontiguousarray((k ^ np.uint32(0xA4093822)) * np.uint32(0x9E3779B1)),
        np.ascontiguousarray((k + np.uint32(0x299F31D0)) * np.uint32(0x85EBCA77)),
    ]
    sources = [krn.tensor(a, device=device) for a in (*counter, *key)]
    words = [krn.empty(codes.size, dtype=T.u32, device=device) for _ in range(4)]
    bench(philox_words[device])(*sources, *words)
    data.check(np.stack([word.numpy() for word in words], axis=1).astype(np.float64))
