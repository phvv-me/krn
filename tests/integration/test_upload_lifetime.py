"""The upload temporary of a host view on every device `krn.devices()` lists. A strided view uploaded by `krn.tensor` is
read exactly after the host array that held it is dropped and the device is synchronised: the device owns the bytes it
was given until the work that reads them completes."""

import gc

import numpy as np

import krn
from krn import Items, Vector, items, kernel
from krn import types as T


@kernel
def copy_vector(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(out.shape[0]):
        out[i] = x[i]


def test_a_strided_view_uploaded_then_dropped_is_read_exactly_on_every_device() -> None:
    for device in krn.devices():
        uploaded = krn.tensor(np.arange(16, dtype=np.float32)[::2], device=device)
        gc.collect()
        out = krn.zeros(8, dtype=T.f32, device=device)
        copy_vector[device](uploaded, out, launch=Items(8))
        device.sync()
        np.testing.assert_array_equal(out.numpy(), np.arange(0, 16, 2, dtype=np.float32))


def test_a_contiguous_upload_copied_on_a_second_stream_after_its_writer_holds_the_same_bytes_on_every_device() -> None:
    for device in krn.devices():
        writer = device.stream()
        with writer:
            uploaded = krn.tensor(np.arange(0, 16, 2, dtype=np.float32), device=device)
        gc.collect()
        copier = device.stream()
        with copier:
            dst = krn.empty(8, dtype=T.f32, device=device)
            device.copy_bytes(dst, uploaded, 8 * 4, after=writer.record()).wait()
        np.testing.assert_array_equal(dst.numpy(), np.arange(0, 16, 2, dtype=np.float32))
