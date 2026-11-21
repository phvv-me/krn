"""A kernel reads the facts of a number type from the type of a value: `x.dtype.eps`, `x.dtype.tiny` and
`x.dtype.bits` are constants of the capture, the fields `T.info` gives the host. Held on every device
`krn.devices()` lists against the limits NumPy and ml_dtypes report for the same formats."""

import ml_dtypes
import numpy as np
import pytest

import krn
from krn import Vector, items, kernel
from krn import types as T

FLOATS = (np.float16, ml_dtypes.bfloat16, np.float32)


@kernel
def facts[F: T.fp](x: Vector[F], above: Vector[F], smallest: Vector[F], bits: Vector[T.i32]) -> None:
    for i in items(x.shape[0]):
        above[i] = x[i] + x.dtype.eps
        smallest[i] = x[i] * 0.0 + x.dtype.tiny
        bits[i] = x.dtype.bits


@pytest.mark.parametrize("kind", FLOATS)
def test_eps_tiny_and_bits_of_the_type_of_a_value_are_its_format_on_every_device(kind: type[np.floating]) -> None:
    limits = ml_dtypes.finfo(kind)
    x = np.ones(3, kind)
    for device in krn.devices():
        above, smallest, bits = np.zeros(3, kind), np.zeros(3, kind), np.zeros(3, np.int32)
        facts[device](x, above, smallest, bits)
        assert (above == kind(1.0 + float(limits.eps))).all(), (device.target.arch, above)
        assert (smallest == kind(float(limits.tiny))).all(), (device.target.arch, smallest)
        assert (bits == 8 * np.dtype(kind).itemsize).all(), (device.target.arch, bits)
