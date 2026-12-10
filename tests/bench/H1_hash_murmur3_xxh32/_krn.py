"""Correctness folder H1 in krn: murmur3_32 and xxh32 of each key, one item per key, from `krn.hashlib`, at seed 0 and
at the seed 0x9E3779B1, the four columns in one launch, checked on every row against the published-algorithm
references of common.py."""

import numpy as np
from kbench import setup

import krn
from krn import Matrix, Vector, items, kernel
from krn import types as T
from krn.hashlib import murmur3, xxh


@kernel
def hash_keys(keys: Vector[T.u32], out: Matrix[T.u32]) -> None:
    for i in items(keys):
        out[i, 0] = murmur3(keys[i], 0)
        out[i, 1] = xxh(keys[i], 0)
        out[i, 2] = murmur3(keys[i], 0x9E3779B1)
        out[i, 3] = xxh(keys[i], 0x9E3779B1)


@setup
def check(data, bench, device):
    with device:
        (keys,) = data.inputs
        out = krn.empty((keys.size, 4), dtype=T.u32, device=device)
        bench(hash_keys)(krn.tensor(np.ascontiguousarray(keys), device=device), out)
        data.check(out.numpy().astype(np.float64))
