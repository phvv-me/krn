"""`min` and `max` of half-precision floats on every device `krn.devices()` lists. Both are exact, so the result equals
NumPy's `np.minimum` and `np.maximum` bit for bit. Metal has half-precision min and max, so a device that refuses them
by name is a printer defect this case keeps red until the fix lands; it is not a case to skip or to lower through
float32."""

import numpy as np

import krn
from krn import Vector, items, kernel, math
from krn import types as T


@kernel
def lowest(a: Vector[T.f16], b: Vector[T.f16], out: Vector[T.f16]) -> None:
    for i in items(a.shape[0]):
        out[i] = math.min(a[i], b[i])


@kernel
def highest(a: Vector[T.f16], b: Vector[T.f16], out: Vector[T.f16]) -> None:
    for i in items(a.shape[0]):
        out[i] = math.max(a[i], b[i])


def test_half_min_and_max_equal_numpy_on_every_device() -> None:
    a = np.array([1.5, -2.0, 3.0, -0.25, 65504.0, -65504.0], np.float16)
    b = np.array([0.5, -1.0, 4.0, 0.25, -65504.0, 65504.0], np.float16)
    for device in krn.devices():
        smaller, larger = np.zeros_like(a), np.zeros_like(a)
        lowest[device](a, b, smaller)
        highest[device](a, b, larger)
        np.testing.assert_array_equal(smaller, np.minimum(a, b), err_msg=f"min on {device}")
        np.testing.assert_array_equal(larger, np.maximum(a, b), err_msg=f"max on {device}")
