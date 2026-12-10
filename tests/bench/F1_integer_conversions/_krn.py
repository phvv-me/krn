"""Correctness folder F1 (integers) in krn: each pattern narrowed from uint16 to int8 (low bits), and read as int16 and
converted to float16 (ties to even), checked on every pattern against the exact integers of common.py."""

import numpy as np
from kbench import setup

import krn
from krn import Vector, items, kernel
from krn import types as T


@kernel
def convert(x: Vector[T.u16], narrowed: Vector[T.i8], rounded: Vector[T.f16]) -> None:
    for i in items(x):
        narrowed[i] = x[i].to(T.i8)
        rounded[i] = x[i].to(T.i16).to(T.f16)


@setup
def check(data, bench, device):
    with device:
        (codes,) = data.inputs
        x = krn.tensor(codes, device=device)
        narrowed, rounded = (
            krn.empty(codes.size, dtype=T.i8, device=device),
            krn.empty(codes.size, dtype=T.f16, device=device),
        )
        bench(convert)(x, narrowed, rounded)
        data.check(np.stack([narrowed.numpy(), rounded.numpy()], axis=1).astype(np.float64))
