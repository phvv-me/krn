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
    for i in items(half):
        widened[i] = half[i].to(T.f32)
        narrowed[i] = half[i].to(T.bf16).to(T.f32)
        brain_wide[i] = brain[i].to(T.f32)


@setup
def check(data, bench, device):
    with device:
        (codes,) = data.inputs
        n = codes.size
        half, brain = (krn.tensor(codes.view(kind), device=device) for kind in (np.float16, ml_dtypes.bfloat16))
        widened, narrowed, brain_wide = (krn.empty(n, dtype=T.f32, device=device) for _ in range(3))
        bench(convert)(half, brain, widened, narrowed, brain_wide)
        columns = [array.numpy().astype(np.float64) for array in (widened, narrowed, brain_wide)]
        data.check(np.stack(columns, axis=1))
