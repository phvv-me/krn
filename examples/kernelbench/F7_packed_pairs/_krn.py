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


@setup
def check(data, device):
    (codes,) = data.inputs
    partners = (codes.astype(np.uint32) * 40503) & 0xFFFF
    words = codes.astype(np.uint32) | (partners << 16)
    columns = []
    for kernel_fn, word_type in ((unpack_u16x2, T.u16x2), (unpack_i16x2, T.i16x2)):
        lanes = [krn.empty(codes.size, dtype=T.f32, device=device) for _ in range(2)]
        repacked = krn.empty(codes.size, dtype=word_type, device=device)
        kernel_fn[device](krn.tensor(words, device=device), *lanes, repacked)
        columns += [lane.numpy() for lane in lanes] + [repacked.numpy()]
    data.check(np.stack(columns, axis=1).astype(np.float64))
