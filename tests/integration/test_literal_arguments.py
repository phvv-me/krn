"""A plain helper takes a Python float literal beside a typed argument as that argument's type, on every device
`krn.devices()` lists, whether the helper is imported or defined in the kernel's own module."""

import numpy as np

import krn
from krn import Items, Vector, grid, kernel
from krn import types as T
from tests.kernels import literal_callers as callers


def double_it(a, b):
    return a * b


def scaled(k):
    return 2.0 * k


@kernel
def literal_only_sum(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    i = grid.thread_rank()
    if i < out.shape[0]:
        out[i] = double_it(2.0, 3.0) + x[i]


@kernel
def literal_only_store(out: Vector[T.f32]) -> None:
    i = grid.thread_rank()
    if i < out.shape[0]:
        out[i] = scaled(3.0)


def test_a_helper_takes_a_python_literal_as_its_typed_neighbours_type_on_every_device() -> None:
    x = np.array([1.0, 2.0, 3.0, -4.5], np.float32)
    expected = (x * np.float32(2.0) + np.float32(1.0) + np.float32(100.0)).astype(np.float32)
    for device in krn.devices():
        for label, entry in (("imported", callers.entry_imported), ("same module", callers.entry_same_module)):
            out = np.zeros(x.size, np.float32)
            entry[device](x, out, launch=Items(x.size))
            np.testing.assert_allclose(out, expected, rtol=1e-6, err_msg=f"{label} on {device.target.arch}")


def test_a_helper_whose_arguments_are_only_float_literals_takes_its_use_type_on_every_device() -> None:
    x = np.array([1.0, 2.0, -4.5, 0.25], np.float32)
    for device in krn.devices():
        summed = np.zeros(x.size, np.float32)
        literal_only_sum[device](x, summed, launch=Items(x.size))
        np.testing.assert_array_equal(summed, x + np.float32(6.0), err_msg=device.target.arch)
        stored = np.zeros(x.size, np.float32)
        literal_only_store[device](stored, launch=Items(x.size))
        np.testing.assert_array_equal(stored, np.full(x.size, 6.0, np.float32), err_msg=device.target.arch)
