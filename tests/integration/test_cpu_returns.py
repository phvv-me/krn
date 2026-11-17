"""Returned arrays on every device `krn.devices()` lists: the shape and element type come from the input and the
declared type, the returned array is a fresh buffer that the input never aliases, a zero-length launch returns an
empty array, and a NumPy copy of a returned array is independent of the device tensor. The return path of the CPU is
the synchronous return (#return-cpu-marshalling). Float32 throughout, because the Apple GPU has no 64-bit float."""

import numpy as np

import krn
from krn import Vector, empty_like, grid, kernel
from krn import types as T


@kernel
def square_as_u8(x: Vector[T.u8]):
    out = empty_like(x, T.u8)
    i = grid.thread_rank()
    if i < x.shape[0]:
        out[i] = x[i] * x[i]
    return out


@kernel
def double_f32(x: Vector[T.f32]):
    out = empty_like(x)
    i = grid.thread_rank()
    if i < x.shape[0]:
        out[i] = x[i] * 2.0
    return out


def test_a_returned_array_has_the_input_shape_and_the_declared_type_on_every_device() -> None:
    x = np.arange(200, dtype=np.uint8)
    for device in krn.devices():
        out = square_as_u8[device](x).numpy()
        assert out.shape == x.shape and out.dtype == np.uint8, str(device.target.arch)
        np.testing.assert_array_equal(out, (x.astype(np.uint16) ** 2).astype(np.uint8), err_msg=str(device.target.arch))


def test_a_returned_array_never_aliases_the_input_on_every_device() -> None:
    x = np.linspace(-3.0, 3.0, 64, dtype=np.float32)
    for device in krn.devices():
        tensor = krn.tensor(x, device=device)
        out = double_f32[device](tensor)
        np.testing.assert_array_equal(out.numpy(), x * np.float32(2.0), err_msg=str(device.target.arch))
        np.testing.assert_array_equal(tensor.numpy(), x, err_msg=str(device.target.arch))


def test_a_zero_length_launch_returns_an_empty_array_on_every_device() -> None:
    x = np.zeros(0, dtype=np.float32)
    for device in krn.devices():
        out = double_f32[device](x).numpy()
        assert out.shape == (0,) and out.dtype == np.float32, str(device.target.arch)


def test_a_numpy_copy_of_a_returned_array_is_independent_of_the_device_tensor_on_every_device() -> None:
    x = np.arange(32, dtype=np.float32)
    for device in krn.devices():
        returned = double_f32[device](x)
        copy = returned.numpy()
        copy[:] = -1.0
        np.testing.assert_array_equal(returned.numpy(), x * np.float32(2.0), err_msg=str(device.target.arch))
