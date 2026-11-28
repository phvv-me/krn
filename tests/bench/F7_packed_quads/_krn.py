"""Correctness folder F7 (packed quads) in krn: `math.unpack` of u8x4 and i8x4 words, each lane converted to float32
with `.to(T.f32)`, and `math.pack` of the four lanes back into a word, over the words of common.py. The words are the
16-bit patterns of the input: lanes 0 and 1 are its bytes, lanes 2 and 3 their complements."""

import numpy as np
from kbench import setup

import krn
from krn import Vector, items, kernel, math
from krn import types as T


@kernel
def unpack_u8x4(
    words: Vector[T.u8x4],
    a: Vector[T.f32],
    b: Vector[T.f32],
    c: Vector[T.f32],
    d: Vector[T.f32],
    repacked: Vector[T.u8x4],
) -> None:
    for i in items(words.shape[0]):
        p, q, r, s = math.unpack(words[i])
        a[i] = p.to(T.f32)
        b[i] = q.to(T.f32)
        c[i] = r.to(T.f32)
        d[i] = s.to(T.f32)
        repacked[i] = math.pack(p, q, r, s)


@kernel
def unpack_i8x4(
    words: Vector[T.i8x4],
    a: Vector[T.f32],
    b: Vector[T.f32],
    c: Vector[T.f32],
    d: Vector[T.f32],
    repacked: Vector[T.i8x4],
) -> None:
    for i in items(words.shape[0]):
        p, q, r, s = math.unpack(words[i])
        a[i] = p.to(T.f32)
        b[i] = q.to(T.f32)
        c[i] = r.to(T.f32)
        d[i] = s.to(T.f32)
        repacked[i] = math.pack(p, q, r, s)


UNPACKS = ((unpack_u8x4, T.u8x4), (unpack_i8x4, T.i8x4))


def _unpack(source, outs, device):
    for (kernel_fn, _), columns in zip(UNPACKS, outs, strict=True):
        kernel_fn[device](source, *columns)


@setup
def check(data, bench, device):
    (codes,) = data.inputs
    source = krn.tensor(codes.astype(np.uint32) | ((codes ^ 0xFFFF).astype(np.uint32) << 16), device=device)
    n = codes.size
    outs = [[krn.empty(n, dtype=t, device=device) for t in (*[T.f32] * 4, word_type)] for _, word_type in UNPACKS]
    bench(_unpack)(source, outs, device)
    data.check(np.stack([out.numpy() for columns in outs for out in columns], axis=1).astype(np.float64))
