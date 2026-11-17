"""Correctness folder F8 in krn: one item per code, widened to float32 with `.to(T.f32)`, one kernel per fp8 family the
device has, checked on every input code against the closed form of common.py. The two fnuz families have no NVIDIA or
Apple device representation (lang's named refusal, D4), so they are not launched: the item is skipped with the count
"unsupported 2 of 4 families", a distinct state that is never a pass."""

import ml_dtypes
import numpy as np
import pytest
from kbench import setup

import krn
from krn import Vector, items, kernel
from krn import types as T

UNSUPPORTED = ("e4m3fnuz", "e5m2fnuz")


@kernel
def decode_e4m3fn(codes: Vector[T.f8e4m3fn], out: Vector[T.f32]) -> None:
    for i in items(codes.shape[0]):
        out[i] = codes[i].to(T.f32)


@kernel
def decode_e5m2(codes: Vector[T.f8e5m2], out: Vector[T.f32]) -> None:
    for i in items(codes.shape[0]):
        out[i] = codes[i].to(T.f32)


@setup
def check(data, device):
    (codes,) = data.inputs
    columns = []
    for kernel_fn, kind in ((decode_e4m3fn, ml_dtypes.float8_e4m3fn), (decode_e5m2, ml_dtypes.float8_e5m2)):
        out = krn.empty(codes.size, dtype=T.f32, device=device)
        kernel_fn[device](krn.tensor(codes.view(kind), device=device), out)
        columns.append(out.numpy())
    supported = np.stack(columns, axis=1)
    np.testing.assert_array_equal(supported, data.expected[:, [0, 2]], err_msg=f"supported families on {device}")
    pytest.skip(
        f"unsupported {len(UNSUPPORTED)} of 4 families: {', '.join(UNSUPPORTED)} have no representation on "
        f"{device.target.arch}; the other 2 families matched the closed form on every code"
    )
