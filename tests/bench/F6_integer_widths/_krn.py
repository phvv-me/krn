"""Correctness folder F6 in krn: each byte's low 8, 4 and 2 bits read signed and unsigned, against the readings of
common.py. The sub-byte widths have no device element type in krn, so each is the plain idiom that stands in for one:
the low bits masked for the unsigned reading, and shifted to the top of an int32 and arithmetically shifted back for
the two's complement reading."""

import numpy as np
from kbench import setup

import krn
from krn import Matrix, Vector, items, kernel
from krn import types as T


@kernel
def widths(codes: Vector[T.u8], out: Matrix[T.i32]) -> None:
    for i in items(codes):
        x = codes[i].to(T.i32)
        out[i, 0] = (x << 24) >> 24
        out[i, 1] = x
        out[i, 2] = (x << 28) >> 28
        out[i, 3] = x & 15
        out[i, 4] = (x << 30) >> 30
        out[i, 5] = x & 3


@setup
def check(data, bench, device):
    with device:
        (codes,) = data.inputs
        out = krn.empty((codes.size, 6), dtype=T.i32, device=device)
        bench(widths)(krn.tensor(codes, device=device), out)
        data.check(out.numpy().astype(np.float64))
