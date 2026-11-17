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


@setup
def check(data, device):
    (codes,) = data.inputs
    words = codes.astype(np.uint32) | ((codes ^ 0xFFFF).astype(np.uint32) << 16)
    columns = []
    for kernel_fn, word_type in ((unpack_u8x4, T.u8x4), (unpack_i8x4, T.i8x4)):
        lanes = [krn.empty(codes.size, dtype=T.f32, device=device) for _ in range(4)]
        repacked = krn.empty(codes.size, dtype=word_type, device=device)
        kernel_fn[device](krn.tensor(words, device=device), *lanes, repacked)
        columns += [lane.numpy() for lane in lanes] + [repacked.numpy()]
    data.check(np.stack(columns, axis=1).astype(np.float64))
