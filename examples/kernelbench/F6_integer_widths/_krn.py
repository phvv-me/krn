"""Correctness folder F6 in krn: each byte read as int8 and as uint8 and widened to int32, checked against the readings
of common.py. The sub-byte widths (i4, u4, i2, u2) have no device element type in krn: a named refusal, so the item
checks the two widths the device has and is then skipped with the count "unsupported 4 of 6 widths"."""

import numpy as np
import pytest
from kbench import setup

import krn
from krn import Vector, items, kernel
from krn import types as T

UNSUPPORTED = ("i4", "u4", "i2", "u2")


@kernel
def widen_i8(x: Vector[T.i8], wide: Vector[T.i32]) -> None:
    for i in items(x.shape[0]):
        wide[i] = x[i].to(T.i32)


@kernel
def widen_u8(x: Vector[T.u8], wide: Vector[T.i32]) -> None:
    for i in items(x.shape[0]):
        wide[i] = x[i].to(T.i32)


@setup
def check(data, device):
    (codes,) = data.inputs
    n = codes.size
    signed, unsigned = krn.empty(n, dtype=T.i32, device=device), krn.empty(n, dtype=T.i32, device=device)
    widen_i8[device](krn.tensor(codes.view(np.int8), device=device), signed)
    widen_u8[device](krn.tensor(codes, device=device), unsigned)
    supported = np.stack([signed.numpy(), unsigned.numpy()], axis=1).astype(np.float64)
    np.testing.assert_array_equal(supported, data.expected[:, [0, 1]], err_msg=f"i8 and u8 on {device}")
    pytest.skip(
        f"unsupported {len(UNSUPPORTED)} of 6 widths: {', '.join(UNSUPPORTED)} have no device element type on "
        f"{device.target.arch}; i8 and u8 matched the readings on every byte"
    )
