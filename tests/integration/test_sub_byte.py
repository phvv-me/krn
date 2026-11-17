"""Sub-byte integer elements (i2, u2, i4, u4) on every device `krn.devices()` lists. A host copy packs two or four
elements to a byte, low lane first, and a load reads one element and widens it to its byte type, so each value equals
the integer it was built from. A store, a tile, an atomic update, a readback and an allocation of packed elements are
refused by name."""

import ml_dtypes
import numpy as np
import pytest

import krn
from krn import Matrix, Vector, atomic, items, kernel
from krn import types as T
from krn.errors import CaptureError, TargetError


@kernel
def widen_i2(x: Vector[T.i2], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = x[i].to(T.f32)


@kernel
def widen_u2(x: Vector[T.u2], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = x[i].to(T.f32)


@kernel
def widen_i4(x: Vector[T.i4], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = x[i].to(T.f32)


@kernel
def widen_u4(x: Vector[T.u4], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = x[i].to(T.f32)


@kernel
def widen_matrix(x: Matrix[T.i4], out: Matrix[T.f32]) -> None:
    for i, j in items(x):
        out[i, j] = x[i, j].to(T.f32)


@kernel
def store_packed(x: Vector[T.i4]) -> None:
    for i in items(x.shape[0]):
        x[i] = x[i]


@kernel
def tile_packed(x: Vector[T.i4], out: Vector[T.f32]) -> None:
    out[0:2] = x[0:2].to(T.f32)


@kernel
def bump_packed(x: Vector[T.i4]) -> None:
    atomic.add(x, 0, 1)


WIDTHS = (
    (widen_i2, ml_dtypes.int2, 2, True),
    (widen_u2, ml_dtypes.uint2, 2, False),
    (widen_i4, ml_dtypes.int4, 4, True),
    (widen_u4, ml_dtypes.uint4, 4, False),
)


def test_every_packed_width_widens_to_its_integer_on_every_device() -> None:
    for device in krn.devices():
        for widen, host, bits, signed in WIDTHS:
            low = -(1 << (bits - 1)) if signed else 0
            want = np.array([v for _ in range(3) for v in range(low, low + (1 << bits))] + [low], np.int64)
            out = np.zeros(want.size, np.float32)
            widen[device](want.astype(host), out)
            np.testing.assert_array_equal(out.astype(np.float64), want, err_msg=f"{host.__name__} on {device}")


def test_a_strided_host_matrix_packs_its_logical_elements_on_every_device() -> None:
    grid = np.arange(30).reshape(5, 6) % 16 - 8
    source = grid.astype(ml_dtypes.int4)[:, ::2]
    assert not source.flags.c_contiguous
    for device in krn.devices():
        out = np.zeros(source.shape, np.float32)
        widen_matrix[device](source, out)
        np.testing.assert_array_equal(out.astype(np.float64), grid[:, ::2].astype(np.float64), err_msg=f"on {device}")


def test_an_empty_packed_array_launches_on_every_device() -> None:
    for device in krn.devices():
        out = np.zeros(0, np.float32)
        widen_i4[device](np.zeros(0, ml_dtypes.int4), out)
        assert out.shape == (0,)


def test_a_store_into_packed_elements_is_refused_by_name_on_every_device() -> None:
    for device in krn.devices():
        with pytest.raises(CaptureError, match=r"a store into `x` is not built for i4 elements"):
            store_packed[device](np.zeros(3, ml_dtypes.int4))


def test_a_tile_or_an_atomic_update_of_packed_elements_is_refused_by_name_on_every_device() -> None:
    for device in krn.devices():
        with pytest.raises(CaptureError, match=r"a tile of `x` is not built for i4 elements"):
            tile_packed[device](np.zeros(3, ml_dtypes.int4), np.zeros(3, np.float32))
        with pytest.raises(CaptureError, match=r"`atomic.add` is not built for i4 elements"):
            bump_packed[device](np.zeros(3, ml_dtypes.int4))


def test_packed_elements_are_neither_read_back_nor_allocated_by_name_on_every_device() -> None:
    for device in krn.devices():
        tensor = krn.tensor(np.array([1, -2, 3], dtype=ml_dtypes.int4), device=device)
        with pytest.raises(TargetError, match=r"read back i4 elements"):
            tensor.numpy()
        with pytest.raises(TargetError, match=r"allocate i4 elements"):
            krn.empty(3, dtype=T.i4, device=device)


def test_a_packed_parameter_refuses_an_array_of_another_width_by_name_on_every_device() -> None:
    for device in krn.devices():
        with pytest.raises(TypeError, match=r"`x` is declared i4 and its argument is u4"):
            widen_i4[device](np.zeros(2, ml_dtypes.uint4), np.zeros(2, np.float32))
