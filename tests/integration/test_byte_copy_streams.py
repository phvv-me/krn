"""Byte copies between streams on every device `krn.devices()` lists. A tensor written on one stream and copied on
another, ordered after the writing stream's event, holds the same bytes as the tensor it was copied from; a copy past
the end of its source is refused by name; and a copy between tensors of two different devices is refused by name.

CUDA expectations, for the card round (item 4 of card-pack-16): the same-device copy is the case the CUDA copy route
marks NEEDS CUDA RUN, and it must pass on silo or pedro-cvlab. On a host with one NVIDIA card, the cross-device pairs
are the card with the CPU device, which must refuse with a TypeError matching "takes (two|CUDA) .*tensors", as the Mac
pairs do."""

import numpy as np
import pytest

import krn
from krn import Items, Vector, items, kernel
from krn import types as T

N = 1 << 16  # 256 KiB of float32 per tensor
NBYTES = 4 * N


@kernel
def affine(x: Vector[T.f32], y: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        y[i] = 2.0 * x[i] + 1.0


def test_a_copy_on_a_second_stream_holds_the_bytes_written_on_the_first_on_every_device() -> None:
    host = np.arange(N, dtype=np.float32)
    for device in krn.devices():
        launch = device.launcher(affine, Items(N))
        writer = device.stream()
        with writer:
            src = krn.empty(N, dtype=T.f32, device=device)
            launch(krn.tensor(host, device=device), src)
        copier = device.stream()
        with copier:
            dst = krn.empty(N, dtype=T.f32, device=device)
            device.copy_bytes(dst, src, NBYTES, after=writer.record()).wait()
        np.testing.assert_array_equal(dst.numpy(), 2.0 * host + 1.0, err_msg=str(device))


def test_a_copy_past_the_end_of_its_source_is_refused_by_name_on_every_device() -> None:
    host = np.arange(N, dtype=np.float32)
    for device in krn.devices():
        src, dst = krn.tensor(host, device=device), krn.empty(N, dtype=T.f32, device=device)
        with pytest.raises(ValueError, match="needs a source of at least") as refused:
            device.copy_bytes(dst, src, NBYTES + 4, after=device.record())
        assert "got" in str(refused.value), (device, str(refused.value))


def test_a_copy_between_tensors_of_two_devices_is_refused_by_name_on_every_device() -> None:
    host = np.arange(N, dtype=np.float32)
    devices = list(krn.devices())
    for device in devices:
        dst = krn.empty(N, dtype=T.f32, device=device)
        for other in devices:
            if other is device:
                continue
            src = krn.tensor(host, device=other)
            with pytest.raises(TypeError, match=r"takes (two|CUDA) .*tensors"):
                device.copy_bytes(dst, src, NBYTES, after=device.record())
