"""Correctness folder H1 in krn: murmur3_32 and xxh32 of each key, one item per key, from `krn.hashlib`, at seed 0 and
at the seed 0x9E3779B1, checked on every row against the published-algorithm references of common.py."""

import numpy as np
from kbench import setup

import krn
from krn import Vector, items, kernel
from krn import types as T
from krn.hashlib import murmur3_32, xxh32

PRIME32_1 = 0x9E3779B1


@kernel
def hash_keys(keys: Vector[T.u32], seeds: Vector[T.u32], murmur: Vector[T.u32], xxh: Vector[T.u32]) -> None:
    for i in items(keys.shape[0]):
        murmur[i] = murmur3_32(keys[i], seeds[i])
        xxh[i] = xxh32(keys[i], seeds[i])


@setup
def check(data, device):
    (keys,) = data.inputs
    keys = np.ascontiguousarray(keys)
    columns = []
    for seed in (0, PRIME32_1):
        seeds = np.full(keys.size, seed, np.uint32)
        murmur, xxh = (krn.empty(keys.size, dtype=T.u32, device=device) for _ in range(2))
        hash_keys[device](krn.tensor(keys, device=device), krn.tensor(seeds, device=device), murmur, xxh)
        columns += [murmur.numpy(), xxh.numpy()]
    data.check(np.stack(columns, axis=1).astype(np.float64))
