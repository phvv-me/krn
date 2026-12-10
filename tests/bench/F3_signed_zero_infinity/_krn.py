"""Correctness folder F3 in krn: each float16 pattern widened to float32 (exact), then math.copysign(1, x),
math.signbit(x), x == 0 and the NaN test x != x. The sign of a NaN is unspecified (numerics.md), so the sign columns
of NaN rows are set to NaN on the host after the device has reported the NaN test; the zero and NaN tests are device
values."""

import numpy as np
from kbench import setup

import krn
from krn import Vector, items, kernel, math
from krn import types as T


@kernel
def signs(
    x: Vector[T.f16],
    unit: Vector[T.f32],
    negative: Vector[T.u1],
    zero: Vector[T.u1],
    nan: Vector[T.u1],
) -> None:
    for i in items(x):
        v = x[i].to(T.f32)
        unit[i] = math.copysign(T.f32(1.0), v)
        negative[i] = math.signbit(v)
        zero[i] = v == 0
        nan[i] = v != v


@setup
def check(data, bench, device):
    with device:
        (codes,) = data.inputs
        n = codes.size
        x = krn.tensor(codes.view(np.float16), device=device)
        unit, negative, zero, nan = (krn.empty(n, dtype=T.f32 if i == 0 else T.u1, device=device) for i in range(4))
        bench(signs)(x, unit, negative, zero, nan)
        is_nan = np.asarray(nan.numpy(), bool)
        unit_values = np.where(is_nan, np.nan, unit.numpy().astype(np.float64))
        negative_values = np.where(is_nan, np.nan, np.asarray(negative.numpy(), np.float64))
        columns = [
            unit_values,
            negative_values,
            np.asarray(zero.numpy(), np.float64),
            np.asarray(nan.numpy(), np.float64),
        ]
        data.check(np.stack(columns, axis=1))
