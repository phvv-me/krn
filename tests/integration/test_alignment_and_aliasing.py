"""Alignment and aliasing of array arguments on every device `krn.devices()` lists (feature-coverage M4).

A NumPy view whose byte offset or strides are not multiples of its element size cannot be read as elements, so the view
is refused by name before any device work, and the aligned copy the caller makes reads exactly. Two arguments of one
launch whose bytes overlap are refused by name when one of them is written, a TypeError naming both
(lang-decision-overlap, docs/borrows.md). Overlapping arguments that are only read are allowed and read exactly. Device
tensors have no host bytes, so the host check does not see their overlap: the device row below is red until the check
reads device extents.
"""

import numpy as np
import pytest

import krn
from krn import Matrix, Vector, items, kernel
from krn import types as T
from krn.errors import UnalignedArrayError


@kernel
def copy(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(out.shape[0]):
        out[i] = x[i]


@kernel
def copy_matrix(x: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    for i in items(out.shape[0]):
        for j in range(out.shape[1]):
            out[i, j] = x[i, j]


@kernel
def add(x: Vector[T.f32], y: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(out.shape[0]):
        out[i] = x[i] + y[i]


@kernel
def add_matrix(x: Matrix[T.f32], y: Matrix[T.f32], out: Matrix[T.f32]) -> None:
    for i in items(out.shape[0]):
        for j in range(out.shape[1]):
            out[i, j] = x[i, j] + y[i, j]


def misaligned_bytes() -> np.ndarray:
    """Eight float32 values that start at byte 1 of their storage, so each element is off its natural boundary."""
    raw = np.zeros(40, np.uint8)
    raw[1:33] = np.arange(1, 9, dtype=np.float32).view(np.uint8)
    return raw[1:33].view(np.float32)


def misaligned_field() -> np.ndarray:
    """The float32 field of a packed record of a byte and a float32: stride 5, byte offset 1."""
    records = np.zeros(8, dtype=[("tag", np.uint8), ("value", np.float32)])
    records["value"] = np.arange(1, 9, dtype=np.float32)
    return records["value"]


@pytest.mark.parametrize("view", [misaligned_bytes, misaligned_field], ids=["byte view", "packed field"])
def test_a_misaligned_view_is_refused_by_name_and_its_copy_reads_exactly_on_every_device(view) -> None:
    array = view()
    assert not array.flags.aligned
    for device in krn.devices():
        out = krn.zeros(8, dtype=T.f32, device=device)
        with pytest.raises(UnalignedArrayError, match=r"krn never copies silently") as refused:
            copy[device](array, out)
        assert "float32" in str(refused.value), str(refused.value)
        with pytest.raises(UnalignedArrayError, match=r"krn never copies silently"):
            krn.tensor(array, device=device)
        copy[device](np.array(array), out)
        np.testing.assert_array_equal(out.numpy(), array, err_msg=f"the copy on {device}")


def test_a_written_host_argument_that_overlaps_another_is_refused_by_name_on_every_device() -> None:
    base = np.arange(12, dtype=np.float32)
    for device in krn.devices():
        with pytest.raises(TypeError, match=r"`out` overlaps `x`"):
            copy[device](base[:8], base[4:12])
        with pytest.raises(TypeError, match=r"`out` overlaps `x`"):
            copy[device](base, base)


def test_a_read_only_array_as_the_written_argument_is_refused_by_name_on_every_device() -> None:
    out = np.zeros(8, np.float32)
    out.flags.writeable = False
    for device in krn.devices():
        with pytest.raises(TypeError, match="is read-only but the kernel stores to it"):
            copy[device](np.arange(8, dtype=np.float32), out)


def test_a_written_device_tensor_that_overlaps_another_is_refused_by_name_on_every_device() -> None:
    """A square device matrix written through its own transpose: each thread reads what another writes, so the launch
    must refuse it. The host check cannot see this (a device tensor has no host bytes), so every device fails here."""
    base = np.arange(16, dtype=np.float32).reshape(4, 4)
    for device in krn.devices():
        matrix = krn.tensor(base, device=device)
        with pytest.raises(TypeError, match=r"`out` overlaps `x`"):
            copy_matrix[device](matrix, matrix.T)
        with pytest.raises(TypeError, match=r"`out` overlaps `x`"):
            copy_matrix[device](matrix, matrix)


def test_overlapping_arguments_that_are_only_read_are_read_exactly_on_every_device() -> None:
    base = np.arange(12, dtype=np.float32)
    square = np.arange(16, dtype=np.float32).reshape(4, 4)
    for device in krn.devices():
        out = krn.zeros(8, dtype=T.f32, device=device)
        add[device](base[:8], base[4:12], out)
        np.testing.assert_array_equal(out.numpy(), base[:8] + base[4:12], err_msg=f"host views on {device}")
        matrix = krn.tensor(square, device=device)
        total = krn.tensor(np.zeros((4, 4), np.float32), device=device)
        add_matrix[device](matrix, matrix.T, total)
        np.testing.assert_array_equal(total.numpy(), square + square.T, err_msg=f"device views on {device}")
