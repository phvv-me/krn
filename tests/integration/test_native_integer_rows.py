"""Operations whose Apple row prints a raw integer symbol run on every Apple device `krn.devices()` lists:
the population count, leading zeros and trailing zeros of u32 words, and the leading zeros of i32 words, match
their references, and each count of zero is the width of the type. The IR of each kernel names the row's symbol."""

import numpy as np

import krn
from krn import Items, Vector, grid, kernel
from krn import types as T
from krn._internals.operation import native, operation
from krn.compiler.dtypes import I32, U32
from krn.debug import capture
from krn.facts.targets import Apple
from krn.math import clz, popc


@native(Apple, air={U32: "air.popcount.i32"})
@operation
def count_bits(x: T.u32) -> T.u32:
    return popc(x)


@native(Apple, air={U32: "air.clz.i32"})
@operation
def leading_zeros(x: T.u32) -> T.u32:
    return clz(x)


@native(Apple, air={U32: "air.ctz.i32"})
@operation
def trailing_zeros(x: T.u32) -> T.u32:
    return popc((x & (0 - x)) - 1)


@native(Apple, air={I32: "air.clz.i32"})
@operation
def leading_zeros_signed(x: T.i32) -> T.i32:
    return clz(x).to(T.i32)


@kernel
def count_bits_entry(x: Vector[T.u32], out: Vector[T.u32]) -> None:
    i = grid.thread_rank()
    out[i] = count_bits(x[i])


@kernel
def leading_zeros_entry(x: Vector[T.u32], out: Vector[T.u32]) -> None:
    i = grid.thread_rank()
    out[i] = leading_zeros(x[i])


@kernel
def trailing_zeros_entry(x: Vector[T.u32], out: Vector[T.u32]) -> None:
    i = grid.thread_rank()
    out[i] = trailing_zeros(x[i])


@kernel
def leading_zeros_signed_entry(x: Vector[T.i32], out: Vector[T.i32]) -> None:
    i = grid.thread_rank()
    out[i] = leading_zeros_signed(x[i])


def _words() -> np.ndarray:
    random = np.random.default_rng(41).integers(0, np.iinfo(np.uint32).max, size=256, dtype=np.uint32, endpoint=True)
    return np.concatenate([random, np.array([0, 1, 0x80000000, 0xFFFFFFFF], np.uint32)])


def _leading(word: int, width: int) -> int:
    return width - (word & (2**width - 1)).bit_length()


def _trailing(word: int) -> int:
    return 32 if word == 0 else (word & -word).bit_length() - 1


def test_popcount_of_u32_matches_numpy_on_every_apple_device() -> None:
    x = _words()
    for device in krn.devices():
        if not isinstance(device.target, Apple):
            continue
        assert "air.popcount.i32" in repr(capture(count_bits_entry, target=device.target).body), device
        out = np.zeros_like(x)
        count_bits_entry[device](x, out, launch=Items(x.size))
        assert np.array_equal(out, np.bitwise_count(x).astype(np.uint32)), (device, out[:4])


def test_leading_zeros_of_u32_counts_the_width_for_zero_on_every_apple_device() -> None:
    x = _words()
    expected = np.array([_leading(int(word), 32) for word in x], np.uint32)
    for device in krn.devices():
        if not isinstance(device.target, Apple):
            continue
        assert "air.clz.i32" in repr(capture(leading_zeros_entry, target=device.target).body), device
        out = np.zeros_like(x)
        leading_zeros_entry[device](x, out, launch=Items(x.size))
        assert np.array_equal(out, expected), (device, out[:4], expected[:4])


def test_trailing_zeros_of_u32_counts_the_width_for_zero_on_every_apple_device() -> None:
    x = _words()
    expected = np.array([_trailing(int(word)) for word in x], np.uint32)
    for device in krn.devices():
        if not isinstance(device.target, Apple):
            continue
        assert "air.ctz.i32" in repr(capture(trailing_zeros_entry, target=device.target).body), device
        out = np.zeros_like(x)
        trailing_zeros_entry[device](x, out, launch=Items(x.size))
        assert np.array_equal(out, expected), (device, out[:4], expected[:4])


def test_leading_zeros_of_i32_reads_the_sign_bit_as_a_set_bit_on_every_apple_device() -> None:
    x = _words().view(np.int32)
    expected = np.array([_leading(int(word), 32) for word in x], np.int32)
    for device in krn.devices():
        if not isinstance(device.target, Apple):
            continue
        assert "air.clz.i32" in repr(capture(leading_zeros_signed_entry, target=device.target).body), device
        out = np.zeros_like(x)
        leading_zeros_signed_entry[device](x, out, launch=Items(x.size))
        assert np.array_equal(out, expected), (device, out[:4], expected[:4])
