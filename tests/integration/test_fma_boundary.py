"""Fused and separate multiply-add on every device `krn.devices()` lists. A product stored in a local rounds before
the sum, so `p = a * b; p + c` gives the separately rounded result, while `math.fma(a, b, c)` rounds once. With
a = 1 + 2**-23, b = 1 - 2**-23 and c = -1 the two differ: the separate form gives 0.0 and the fused form gives
-2**-46. The references are NumPy's float32 arithmetic, which rounds each operation, and NumPy's float64 product,
which holds the exact value."""

import numpy as np

import krn
from krn import Vector, items, kernel
from krn import math as kmath
from krn import types as T


@kernel
def separate(a: Vector[T.f32], b: Vector[T.f32], c: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(a.shape[0]):
        p = a[i] * b[i]
        out[i] = p + c[i]


@kernel
def fused(a: Vector[T.f32], b: Vector[T.f32], c: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(a.shape[0]):
        out[i] = kmath.fma(a[i], b[i], c[i])


def test_a_stored_product_rounds_before_the_sum_and_math_fma_rounds_once_on_every_device() -> None:
    a = np.array([1 + 2**-23], np.float32)
    b = np.array([1 - 2**-23], np.float32)
    c = np.array([-1.0], np.float32)
    separate_want = a * b + c
    fused_want = (a.astype(np.float64) * b.astype(np.float64) + c.astype(np.float64)).astype(np.float32)
    assert separate_want[0] == 0.0 and fused_want[0] == -(2.0**-46)
    for device in krn.devices():
        out = krn.empty(1, dtype=T.f32, device=device)
        separate[device](krn.tensor(a, device=device), krn.tensor(b, device=device), krn.tensor(c, device=device), out)
        np.testing.assert_array_equal(out.numpy(), separate_want, err_msg=str(device.target.arch))

        out = krn.empty(1, dtype=T.f32, device=device)
        fused[device](krn.tensor(a, device=device), krn.tensor(b, device=device), krn.tensor(c, device=device), out)
        np.testing.assert_array_equal(out.numpy(), fused_want, err_msg=str(device.target.arch))
