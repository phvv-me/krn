"""Packed float4 elements (f4e2m1x2) on every device `krn.devices()` lists. A host float4 array passed to a parameter
declared `f4e2m1x2` is copied packed, two codes to a byte with the low nibble first, and a load reads one code and
decodes it through the E2M1 format, so each value equals ml_dtypes' float4_e2m1fn decode of its code (the OCP MX v1.0
closed form, signed zero included). A store, a readback and an allocation of packed elements are refused by name, and a
device tensor of unpacked float4 is refused for a packed parameter."""

import ml_dtypes
import numpy as np
import pytest

import krn
from krn import Items, Matrix, Vector, items, kernel
from krn import types as T
from krn.errors import CaptureError, TargetError


@kernel
def widen(x: Vector[T.f4e2m1x2], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = x[i].to(T.f32)


@kernel
def widen_matrix(x: Matrix[T.f4e2m1x2], out: Matrix[T.f32]) -> None:
    for i, j in items(x):
        out[i, j] = x[i, j].to(T.f32)


@kernel
def store_packed(x: Vector[T.f4e2m1x2]) -> None:
    for i in items(x.shape[0]):
        x[i] = x[i]


def _assert_same_floats(got: np.ndarray, want: np.ndarray, device: str) -> None:
    assert np.array_equal(got, want), f"values on {device}"
    assert np.array_equal(np.signbit(got), np.signbit(want)), f"signs of zero on {device}"


def test_every_fp4_code_decodes_as_ml_dtypes_on_every_device() -> None:
    host = (np.arange(1001, dtype=np.uint8) % 16).view(ml_dtypes.float4_e2m1fn)
    want = host.astype(np.float32)
    for device in krn.devices():
        out = np.zeros(host.size, np.float32)
        widen[device](host, out, launch=Items(host.size))
        _assert_same_floats(out, want, device.target.arch)


def test_every_byte_decodes_both_of_its_nibbles_low_first_on_every_device() -> None:
    nibbles = np.stack([np.arange(256) & 15, np.arange(256) >> 4], axis=1).ravel().astype(np.uint8)
    host = nibbles.view(ml_dtypes.float4_e2m1fn)
    want = host.astype(np.float32)
    for device in krn.devices():
        out = np.zeros(host.size, np.float32)
        widen[device](host, out, launch=Items(host.size))
        _assert_same_floats(out, want, device.target.arch)


def test_a_strided_fp4_matrix_decodes_its_logical_elements_on_every_device() -> None:
    rng = np.random.default_rng(1)
    host = rng.integers(0, 16, size=(37, 38), dtype=np.uint8).view(ml_dtypes.float4_e2m1fn)[:, ::2]
    want = host.astype(np.float32)
    for device in krn.devices():
        out = np.zeros(host.shape, np.float32)
        widen_matrix[device](host, out)
        _assert_same_floats(out, want, device.target.arch)


def test_a_store_into_packed_fp4_is_refused_by_name_on_every_device() -> None:
    host = np.zeros(8, ml_dtypes.float4_e2m1fn)
    for device in krn.devices():
        with pytest.raises(CaptureError, match=r"a store into `x` is not built for f4e2m1x2 elements"):
            store_packed[device](host)


def test_a_device_tensor_of_unpacked_fp4_is_refused_for_a_packed_parameter_on_every_device() -> None:
    host = np.zeros(8, ml_dtypes.float4_e2m1fn)
    for device in krn.devices():
        out = np.zeros(host.size, np.float32)
        with pytest.raises(TypeError, match=r"declared f4e2m1x2 and its argument is f4e2m1"):
            widen[device](krn.tensor(host, device=device), out)


def test_packed_fp4_elements_are_neither_read_back_nor_allocated_by_name_on_every_device() -> None:
    for device in krn.devices():
        tensor = device._upload(np.zeros(3, ml_dtypes.float4_e2m1fn), packed=True)
        with pytest.raises(TargetError, match=r"read back f4e2m1x2 elements"):
            tensor.numpy()
        with pytest.raises(TargetError, match=r"allocate f4e2m1x2 elements"):
            krn.empty(3, dtype=T.f4e2m1x2, device=device)
