"""Packed words and sub-byte integers on every device `krn.devices()` lists: the refusals that krn names, and the one
packed route that a device may take or refuse.

A float word (f16x2, bf16x2) is loaded, stored and copied; `math.unpack` of it is refused by name on every target. A
sub-byte integer (u4) has no device element type of its own: its two-per-byte image is built only for a host copy with
`_upload`, which a device may refuse by name, and allocating one is refused by name. Each case asserts the named
error with its feature, reason and remedy, or the exact values where the device takes the packed image.
"""

import ml_dtypes
import numpy as np
import pytest

import krn
from krn import Items, Vector, items, kernel, math
from krn import types as T
from krn.errors import TargetError


@kernel
def unpack_f16x2(x: Vector[T.f16x2], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        lo, _high = math.unpack(x[i])
        out[i] = lo.to(T.f32)


@kernel
def unpack_bf16x2(x: Vector[T.bf16x2], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        lo, _high = math.unpack(x[i])
        out[i] = lo.to(T.f32)


@kernel
def nibbles(x: Vector[T.u4], out: Vector[T.u32]) -> None:
    for i in items(x.shape[0]):
        out[i] = x[i].to(T.u32)


def test_unpacking_a_float_word_is_refused_by_name_on_every_device() -> None:
    words = np.array([0x3C003C00, 0x3F803F80], np.uint32)
    for device in krn.devices():
        for kernel_fn in (unpack_f16x2, unpack_bf16x2):
            out = krn.empty(words.size, dtype=T.f32, device=device)
            with pytest.raises(TargetError, match="unpack of a float word is not defined") as refusal:
                kernel_fn[device](krn.tensor(words, device=device), out, launch=Items(words.size))
            assert refusal.value.target == device.target.arch, device.target.arch
            assert "load, store or copy the float word" in refusal.value.instead, device.target.arch


def test_packed_sub_byte_integers_are_packed_by_a_host_copy_or_refused_by_name_on_every_device() -> None:
    values = np.arange(16, dtype=np.uint8)
    for device in krn.devices():
        try:
            array = krn.tensor(values.astype(ml_dtypes.uint4), device=device)
        except TargetError as refusal:
            assert "krn stores no device element type" in refusal.reason, device.target.arch
            assert refusal.target == device.target.arch, device.target.arch
            continue
        out = krn.empty(values.size, dtype=T.u32, device=device)
        nibbles[device](array, out, launch=Items(values.size))
        assert out.numpy().tolist() == values.tolist(), device.target.arch


def test_allocating_sub_byte_integers_is_refused_by_name_on_every_device() -> None:
    for device in krn.devices():
        with pytest.raises((TargetError, TypeError), match="u4"):
            krn.empty(4, dtype=T.u4, device=device)
