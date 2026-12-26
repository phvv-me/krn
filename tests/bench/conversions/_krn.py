"""Conversions in krn, on every pattern: each float16 widened to float32, narrowed to bfloat16 (ties to even) and
widened back, and each bfloat16 widened to float32, or each uint16 narrowed to int8 (low bits), and read as int16 and
converted to float16 (ties to even)."""

import ml_dtypes
import numpy as np
from kbench import setup

import krn
from krn import Vector, items, kernel
from krn import types as T


@kernel
def convert_floats(
    half: Vector[T.f16],
    brain: Vector[T.bf16],
    widened: Vector[T.f32],
    narrowed: Vector[T.f32],
    brain_wide: Vector[T.f32],
) -> None:
    for i in items(half):
        widened[i] = half[i]
        narrowed[i] = half[i].to(T.bf16)
        brain_wide[i] = brain[i]


@kernel
def convert_integers(x: Vector[T.u16], narrowed: Vector[T.i8], rounded: Vector[T.f16]) -> None:
    for i in items(x):
        narrowed[i] = x[i].to(T.i8)
        rounded[i] = x[i].to(T.i16)


@setup
def check(data, bench, device):
    (codes,), integers = data.inputs, data.params["kind"] == "integers"
    views = (np.uint16,) if integers else (np.float16, ml_dtypes.bfloat16)
    results = (T.i8, T.f16) if integers else (T.f32, T.f32, T.f32)
    with device:
        held = [krn.tensor(codes.view(kind), device=device) for kind in views]
        outs = [krn.empty(codes.size, dtype=kind, device=device) for kind in results]
        bench(convert_integers if integers else convert_floats)(*held, *outs)
        data.check(np.stack([out.numpy().astype(np.float64) for out in outs], axis=1))
