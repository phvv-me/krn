"""Correctness folder F7 (packed pairs) in krn: `math.unpack` of u16x2 and i16x2 words, each lane converted to float32
with `.to(T.f32)`, and `math.pack` of the two lanes back into a word, over the words of common.py: lane 0 is each input
code and lane 1 its partner under the bijection of common.py."""

import numpy as np
from kbench import setup

import krn
from krn import Vector, items, kernel, math
from krn import types as T


@kernel
def unpack_u16x2(words: Vector[T.u16x2], a: Vector[T.f32], b: Vector[T.f32], repacked: Vector[T.u16x2]) -> None:
    for i in items(words.shape[0]):
        p, q = math.unpack(words[i])
        a[i] = p.to(T.f32)
        b[i] = q.to(T.f32)
        repacked[i] = math.pack(p, q)


@kernel
def unpack_i16x2(words: Vector[T.i16x2], a: Vector[T.f32], b: Vector[T.f32], repacked: Vector[T.i16x2]) -> None:
    for i in items(words.shape[0]):
        p, q = math.unpack(words[i])
        a[i] = p.to(T.f32)
        b[i] = q.to(T.f32)
        repacked[i] = math.pack(p, q)


UNPACKS = ((unpack_u16x2, T.u16x2), (unpack_i16x2, T.i16x2))


def _unpack(source, outs, device):
    for (kernel_fn, _), columns in zip(UNPACKS, outs, strict=True):
        kernel_fn[device](source, *columns)


@setup
def check(data, bench, device):
    (codes,) = data.inputs
    partners = (codes.astype(np.uint32) * 40503) & 0xFFFF
    source = krn.tensor(codes.astype(np.uint32) | (partners << 16), device=device)
    n = codes.size
    outs = [[krn.empty(n, dtype=t, device=device) for t in (T.f32, T.f32, word_type)] for _, word_type in UNPACKS]
    bench(_unpack)(source, outs, device)
    data.check(np.stack([out.numpy() for columns in outs for out in columns], axis=1).astype(np.float64))
