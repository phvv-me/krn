"""Correctness folder F9 (fp6 codes) in krn: every code of E2M3 and E3M2, widened to float32 with `.to(T.f32)` and
re-encoded from that value with `.to(f6)`, against the closed form of common.py. Each format is one kernel specialized
on its element type: fp6 is stored one code to a byte, and its packed three-quarter storage has no device array yet."""

import ml_dtypes
import numpy as np
from kbench import setup

import krn
from krn import Vector, items, kernel
from krn import types as T


@kernel
def roundtrip[E: T.fp](codes: Vector[E], value: T.vf32, back: Vector[E]) -> None:
    for i in items(codes):
        x = codes[i].to(T.f32)
        value[i] = x
        back[i] = x


def _roundtrip(formats, device):
    with device:
        for source, value, back in formats:
            roundtrip(source, value, back)


@setup
def check(data, bench, device):
    (codes,) = data.inputs
    formats = [
        (
            krn.tensor(codes.view(kind), device=device),
            krn.empty(codes.size, dtype=T.f32, device=device),
            krn.empty(codes.size, dtype=element, device=device),
        )
        for kind, element in ((ml_dtypes.float6_e2m3fn, T.f6e2m3), (ml_dtypes.float6_e3m2fn, T.f6e3m2))
    ]
    bench(_roundtrip)(formats, device)
    columns = [column for _, value, back in formats for column in (value.numpy(), back.numpy().view(np.uint8))]
    out = np.stack(columns, axis=1).astype(np.float64)
    expected = data.expected
    np.testing.assert_array_equal(
        np.signbit(out[:, [0, 2]]), np.signbit(expected[:, [0, 2]]), err_msg=f"zero signs on {device}"
    )
    data.check(out)
