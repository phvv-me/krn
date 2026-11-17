"""Correctness folder F1 in krn: each float16 pattern widened to float32, narrowed to bfloat16 (ties to even) and
widened back, and each bfloat16 pattern widened to float32, checked on every pattern against common.py's rationals."""

import ml_dtypes
import numpy as np
from kbench import setup

import krn
from krn import Vector, items, kernel
from krn import types as T


@kernel
def convert(
    half: Vector[T.f16],
    brain: Vector[T.bf16],
    widened: Vector[T.f32],
    narrowed: Vector[T.f32],
    brain_wide: Vector[T.f32],
) -> None:
    for i in items(half.shape[0]):
        widened[i] = half[i].to(T.f32)
        narrowed[i] = half[i].to(T.bf16).to(T.f32)
        brain_wide[i] = brain[i].to(T.f32)


@setup
def check(data, device):
    (codes,) = data.inputs
    n = codes.size
    widened, narrowed, brain_wide = (
        krn.empty(n, dtype=T.f32, device=device),
        krn.empty(n, dtype=T.f32, device=device),
        krn.empty(n, dtype=T.f32, device=device),
    )
    convert[device](
        krn.tensor(codes.view(np.float16), device=device),
        krn.tensor(codes.view(ml_dtypes.bfloat16), device=device),
        widened,
        narrowed,
        brain_wide,
    )
    columns = [array.numpy().astype(np.float64) for array in (widened, narrowed, brain_wide)]
    data.check(np.stack(columns, axis=1))
