"""Layouts and views on every device `krn.devices()` lists, each read or written and compared exactly with NumPy's view
of the same elements. A device tensor's transpose is a view (`.T` and `transpose`, read and written through). A kernel
reads a device tensor through its own index arithmetic at an offset of one and two, at a stride of two and three, and
through a transpose at an offset. Those are index arithmetic in the kernel, not device slices: a positive-stride device
slice is an open gap (manager ruling 2026-11-13). A host array that NumPy views as transposed or broadcast is copied to
the device by the call and read by the kernel."""

import numpy as np

import krn
from krn import Matrix, items, kernel
from krn import types as T


@kernel
def copy_items(src: Matrix[T.i32], out: Matrix[T.i32]) -> None:
    for i, j in items(out.shape[0], out.shape[1]):
        out[i, j] = src[i, j]


@kernel
def offset_read(src: Matrix[T.i32], out: Matrix[T.i32]) -> None:
    for i, j in items(out.shape[0], out.shape[1]):
        out[i, j] = src[i + 1, j + 2]


@kernel
def strided_read(src: Matrix[T.i32], out: Matrix[T.i32]) -> None:
    for i, j in items(out.shape[0], out.shape[1]):
        out[i, j] = src[2 * i, 3 * j]


def read(kernel_fn, src, out_shape: tuple[int, int], device) -> np.ndarray:
    """The output of `kernel_fn` read from `src` into a fresh device array of `out_shape`."""
    out = krn.zeros(out_shape, dtype=T.i32, device=device)
    kernel_fn(src, out)
    return out.numpy()


def test_transposed_device_views_and_kernel_index_arithmetic_read_exactly_on_every_device() -> None:
    a = np.arange(12 * 17, dtype=np.int32).reshape(12, 17)
    for device in krn.devices():
        src = krn.tensor(a, device=device)
        cases = (
            ("transpose", copy_items, src.T, a.T),
            ("double transpose", copy_items, src.T.T, a),
            ("transpose(1, 0)", copy_items, src.transpose(1, 0), a.T),
            ("offset by one and two", offset_read, src, a[1:, 2:]),
            ("stride two and three", strided_read, src, a[::2, ::3]),
            ("transpose at an offset", offset_read, src.T, a.T[1:, 2:]),
        )
        for name, kernel_fn, view, want in cases:
            got = read(kernel_fn, view, want.shape, device)
            np.testing.assert_array_equal(got, want, err_msg=f"{name} on {device}")


def test_a_write_through_a_device_transpose_lands_in_the_base_on_every_device() -> None:
    a = np.arange(12 * 17, dtype=np.int32).reshape(12, 17)
    for device in krn.devices():
        base = krn.zeros((17, 12), dtype=T.i32, device=device)
        copy_items(krn.tensor(a, device=device), base.T)
        np.testing.assert_array_equal(base.numpy(), a.T, err_msg=f"write through .T on {device}")


def test_host_transposed_and_broadcast_arrays_are_copied_and_read_exactly_on_every_device() -> None:
    a = np.arange(12 * 17, dtype=np.int32).reshape(12, 17)
    row = np.arange(17, dtype=np.int32)
    for device in krn.devices():
        out = krn.zeros((17, 12), dtype=T.i32, device=device)
        copy_items[device](a.T, out)
        np.testing.assert_array_equal(out.numpy(), a.T, err_msg=f"host transpose on {device}")
        broadcast = np.broadcast_to(row, (12, 17))
        out = krn.zeros((12, 17), dtype=T.i32, device=device)
        copy_items[device](broadcast, out)
        np.testing.assert_array_equal(out.numpy(), broadcast, err_msg=f"host broadcast on {device}")
