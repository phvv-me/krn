"""The general integer functions on every device `krn.devices()` lists, each checked against Python integers over the
type's edge values: zero, the minimum and maximum, the values either side of an overflow boundary, and negative
operands for the signed types. The packed words, the bit counts, the casts and the lane packing have their own
cases with the lanes or the bits written out."""

import numpy as np

import krn
from krn import Items, Vector, items, kernel, math
from krn import types as T
from krn.errors import TargetError
from krn.facts.targets import Apple
from krn.frontend.kernel import Kernel
from krn.runtime.api import Device

I32 = (-(2**31), -(2**31) + 1, -123456789, -7, -2, -1, 0, 1, 2, 7, 123456789, 2**31 - 2, 2**31 - 1)
U32 = (0, 1, 2, 7, 123456789, 2**31 - 1, 2**31, 2**32 - 2, 2**32 - 1)
U64 = (0, 1, 2**32 - 1, 2**32, 2**63 - 1, 2**63, 0x9E3779B97F4A7C15, 2**64 - 2, 2**64 - 1)
I64 = (-(2**63), -(2**63) + 1, -(2**32), -1, 0, 1, 2**32, 2**63 - 2, 2**63 - 1)
I32_MIN, I32_MAX = -(2**31), 2**31 - 1


def _pairs(values: tuple[int, ...], dtype: type[np.generic]) -> tuple[np.ndarray, np.ndarray]:
    """Every ordered pair of the values, as two arrays of one NumPy dtype."""
    left, right = np.meshgrid(np.array(values, dtype=object), np.array(values, dtype=object), indexing="ij")
    return left.ravel().astype(dtype), right.ravel().astype(dtype)


def _wrap(value: int, bits: int, signed: bool) -> int:
    """The low `bits` bits of a Python integer, read as two's complement when the type is signed."""
    span = 1 << bits
    return (value + span // 2) % span - span // 2 if signed else value % span


def _run(kernel_fn: Kernel[..., None], device: Device, arrays: list[np.ndarray], out_dtype: type) -> list[int]:
    out = np.zeros(arrays[0].size, out_dtype)
    kernel_fn[device](*arrays, out, launch=Items(out.size))
    return [int(v) for v in out]


@kernel
def sat_add_i32(a: Vector[T.i32], b: Vector[T.i32], out: Vector[T.i32]) -> None:
    for i in items(a.shape[0]):
        out[i] = math.saturating_add(a[i], b[i])


@kernel
def sat_add_u32(a: Vector[T.u32], b: Vector[T.u32], out: Vector[T.u32]) -> None:
    for i in items(a.shape[0]):
        out[i] = math.saturating_add(a[i], b[i])


@kernel
def sat_sub_i32(a: Vector[T.i32], b: Vector[T.i32], out: Vector[T.i32]) -> None:
    for i in items(a.shape[0]):
        out[i] = math.saturating_sub(a[i], b[i])


@kernel
def sat_sub_u32(a: Vector[T.u32], b: Vector[T.u32], out: Vector[T.u32]) -> None:
    for i in items(a.shape[0]):
        out[i] = math.saturating_sub(a[i], b[i])


@kernel
def abs_diff_i32(a: Vector[T.i32], b: Vector[T.i32], out: Vector[T.u32]) -> None:
    for i in items(a.shape[0]):
        out[i] = math.abs_diff(a[i], b[i])


@kernel
def abs_diff_u32(a: Vector[T.u32], b: Vector[T.u32], out: Vector[T.u32]) -> None:
    for i in items(a.shape[0]):
        out[i] = math.abs_diff(a[i], b[i])


@kernel
def abs_diff_i8(a: Vector[T.i8], b: Vector[T.i8], out: Vector[T.u8]) -> None:
    for i in items(a.shape[0]):
        out[i] = math.abs_diff(a[i], b[i])


@kernel
def abs_diff_i16(a: Vector[T.i16], b: Vector[T.i16], out: Vector[T.u16]) -> None:
    for i in items(a.shape[0]):
        out[i] = math.abs_diff(a[i], b[i])


@kernel
def abs_diff_i64(a: Vector[T.i64], b: Vector[T.i64], out: Vector[T.u64]) -> None:
    for i in items(a.shape[0]):
        out[i] = math.abs_diff(a[i], b[i])


@kernel
def avg_i32(a: Vector[T.i32], b: Vector[T.i32], out: Vector[T.i32]) -> None:
    for i in items(a.shape[0]):
        out[i] = math.avg(a[i], b[i])


@kernel
def avg_u32(a: Vector[T.u32], b: Vector[T.u32], out: Vector[T.u32]) -> None:
    for i in items(a.shape[0]):
        out[i] = math.avg(a[i], b[i])


@kernel
def cdiv_i32(a: Vector[T.i32], b: Vector[T.i32], out: Vector[T.i32]) -> None:
    for i in items(a.shape[0]):
        out[i] = math.cdiv(a[i], b[i])


@kernel
def cdiv_u32(a: Vector[T.u32], b: Vector[T.u32], out: Vector[T.u32]) -> None:
    for i in items(a.shape[0]):
        out[i] = math.cdiv(a[i], b[i])


@kernel
def add_u64(a: Vector[T.u64], b: Vector[T.u64], out: Vector[T.u64]) -> None:
    for i in items(a.shape[0]):
        out[i] = a[i] + b[i]


@kernel
def sub_i64(a: Vector[T.i64], b: Vector[T.i64], out: Vector[T.i64]) -> None:
    for i in items(a.shape[0]):
        out[i] = a[i] - b[i]


@kernel
def mul_u64(a: Vector[T.u64], b: Vector[T.u64], out: Vector[T.u64]) -> None:
    for i in items(a.shape[0]):
        out[i] = a[i] * b[i]


@kernel
def neg_i32(a: Vector[T.i32], out: Vector[T.i32]) -> None:
    for i in items(a.shape[0]):
        out[i] = -a[i]


@kernel
def shl_u64(a: Vector[T.u64], count, out: Vector[T.u64]) -> None:
    for i in items(a.shape[0]):
        out[i] = a[i] << count[i]


@kernel
def cast_u64_u8(a: Vector[T.u64], out: Vector[T.u8]) -> None:
    for i in items(a.shape[0]):
        out[i] = T.u8(a[i])


@kernel
def cast_i32_u16(a: Vector[T.i32], out: Vector[T.u16]) -> None:
    for i in items(a.shape[0]):
        out[i] = T.u16(a[i])


@kernel
def max3_i32(a: Vector[T.i32], b: Vector[T.i32], c: Vector[T.i32], out: Vector[T.i32]) -> None:
    for i in items(a.shape[0]):
        out[i] = math.max(a[i], b[i], c[i])


@kernel
def builtin_min_i32(a: Vector[T.i32], b: Vector[T.i32], out: Vector[T.i32]) -> None:
    for i in items(a.shape[0]):
        out[i] = min(a[i], b[i])


@kernel
def min_u64(a: Vector[T.u64], b: Vector[T.u64], out: Vector[T.u64]) -> None:
    for i in items(a.shape[0]):
        out[i] = math.min(a[i], b[i])


@kernel
def max_u8x4(a: Vector[T.u8x4], b: Vector[T.u8x4], out: Vector[T.u8x4]) -> None:
    for i in items(a.shape[0]):
        out[i] = math.max(a[i], b[i])


@kernel
def sat_add_i8x4(a: Vector[T.i8x4], b: Vector[T.i8x4], out: Vector[T.i8x4]) -> None:
    for i in items(a.shape[0]):
        out[i] = math.saturating_add(a[i], b[i])


@kernel
def pack_u8x4(a: Vector[T.u8], b: Vector[T.u8], c: Vector[T.u8], d: Vector[T.u8], out: Vector[T.u8x4]) -> None:
    for i in items(a.shape[0]):
        out[i] = math.pack(a[i], b[i], c[i], d[i])


@kernel
def unpack_u8x4(x: Vector[T.u8x4], o0: Vector[T.u8], o1: Vector[T.u8], o2: Vector[T.u8], o3: Vector[T.u8]) -> None:
    for i in items(x.shape[0]):
        lo, second, third, top = math.unpack(x[i])
        o0[i] = lo
        o1[i] = second
        o2[i] = third
        o3[i] = top


@kernel
def popc_u32(a: Vector[T.u32], out: Vector[T.u32]) -> None:
    for i in items(a.shape[0]):
        out[i] = math.popc(a[i])


@kernel
def brev_u32(a: Vector[T.u32], out: Vector[T.u32]) -> None:
    for i in items(a.shape[0]):
        out[i] = math.brev(a[i])


@kernel
def clz_u32(a: Vector[T.u32], out: Vector[T.u32]) -> None:
    for i in items(a.shape[0]):
        out[i] = math.clz(a[i])


@kernel
def ffs_u64(a: Vector[T.u64], out: Vector[T.u32]) -> None:
    for i in items(a.shape[0]):
        out[i] = math.ffs(a[i])


@kernel
def sleep_then_copy(a: Vector[T.u32], out: Vector[T.u32]) -> None:
    for i in items(a.shape[0]):
        krn.sleep(a[i])
        out[i] = a[i]


def test_saturating_add_clamps_to_the_type_on_every_device() -> None:
    a, b = _pairs(I32, np.int32)
    expected = [min(I32_MAX, max(I32_MIN, int(x) + int(y))) for x, y in zip(a, b, strict=True)]
    for device in krn.devices():
        assert _run(sat_add_i32, device, [a, b], np.int32) == expected, device.target.arch
    a, b = _pairs(U32, np.uint32)
    expected = [min(2**32 - 1, int(x) + int(y)) for x, y in zip(a, b, strict=True)]
    for device in krn.devices():
        assert _run(sat_add_u32, device, [a, b], np.uint32) == expected, device.target.arch


def test_saturating_sub_clamps_to_the_type_on_every_device() -> None:
    a, b = _pairs(I32, np.int32)
    expected = [min(I32_MAX, max(I32_MIN, int(x) - int(y))) for x, y in zip(a, b, strict=True)]
    for device in krn.devices():
        assert _run(sat_sub_i32, device, [a, b], np.int32) == expected, device.target.arch
    a, b = _pairs(U32, np.uint32)
    expected = [max(0, int(x) - int(y)) for x, y in zip(a, b, strict=True)]
    for device in krn.devices():
        assert _run(sat_sub_u32, device, [a, b], np.uint32) == expected, device.target.arch


def test_abs_diff_is_the_exact_magnitude_on_every_device() -> None:
    a, b = _pairs(I32, np.int32)
    expected = [abs(int(x) - int(y)) for x, y in zip(a, b, strict=True)]
    for device in krn.devices():
        assert _run(abs_diff_i32, device, [a, b], np.uint32) == expected, device.target.arch
    a, b = _pairs(U32, np.uint32)
    expected = [abs(int(x) - int(y)) for x, y in zip(a, b, strict=True)]
    for device in krn.devices():
        assert _run(abs_diff_u32, device, [a, b], np.uint32) == expected, device.target.arch


def test_abs_diff_of_narrow_and_wide_signed_pairs_is_the_unsigned_magnitude_on_every_device() -> None:
    cases = (
        (abs_diff_i8, (-128, -1, 0, 1, 127), np.int8, np.uint8),
        (abs_diff_i16, (-32768, -1, 0, 1, 32767), np.int16, np.uint16),
        (abs_diff_i64, (-(2**63), -1, 0, 1, 2**63 - 1), np.int64, np.uint64),
    )
    for kernel_fn, values, signed, unsigned in cases:
        a, b = _pairs(values, signed)
        expected = [abs(int(x) - int(y)) for x, y in zip(a, b, strict=True)]
        for device in krn.devices():
            assert _run(kernel_fn, device, [a, b], unsigned) == expected, device.target.arch


def test_avg_rounds_half_up_without_overflow_on_every_device() -> None:
    a, b = _pairs(I32, np.int32)
    expected = [(int(x) + int(y) + 1) // 2 for x, y in zip(a, b, strict=True)]
    for device in krn.devices():
        assert _run(avg_i32, device, [a, b], np.int32) == expected, device.target.arch
    a, b = _pairs(U32, np.uint32)
    expected = [(int(x) + int(y) + 1) // 2 for x, y in zip(a, b, strict=True)]
    for device in krn.devices():
        assert _run(avg_u32, device, [a, b], np.uint32) == expected, device.target.arch


def test_cdiv_rounds_the_quotient_up_on_every_device() -> None:
    a, b = _pairs(I32, np.int32)
    keep = [int(y) != 0 and not (int(x) == I32_MIN and int(y) == -1) for x, y in zip(a, b, strict=True)]
    a, b = a[keep], b[keep]
    expected = [-((-int(x)) // int(y)) for x, y in zip(a, b, strict=True)]
    for device in krn.devices():
        assert _run(cdiv_i32, device, [a, b], np.int32) == expected, device.target.arch
    a, b = _pairs(U32, np.uint32)
    keep = [int(y) != 0 for y in b]
    a, b = a[keep], b[keep]
    expected = [-((-int(x)) // int(y)) for x, y in zip(a, b, strict=True)]
    for device in krn.devices():
        assert _run(cdiv_u32, device, [a, b], np.uint32) == expected, device.target.arch


def test_add_sub_mul_wrap_modulo_the_type_on_every_device() -> None:
    a, b = _pairs(U64, np.uint64)
    sums = [_wrap(int(x) + int(y), 64, False) for x, y in zip(a, b, strict=True)]
    products = [_wrap(int(x) * int(y), 64, False) for x, y in zip(a, b, strict=True)]
    for device in krn.devices():
        assert _run(add_u64, device, [a, b], np.uint64) == sums, device.target.arch
        assert _run(mul_u64, device, [a, b], np.uint64) == products, device.target.arch
    a, b = _pairs(I64, np.int64)
    differences = [_wrap(int(x) - int(y), 64, True) for x, y in zip(a, b, strict=True)]
    for device in krn.devices():
        assert _run(sub_i64, device, [a, b], np.int64) == differences, device.target.arch


def test_negation_takes_the_minimum_to_itself_on_every_device() -> None:
    a = np.array(I32, np.int32)
    expected = [_wrap(-int(x), 32, True) for x in a]
    assert expected[I32.index(I32_MIN)] == I32_MIN
    for device in krn.devices():
        assert _run(neg_i32, device, [a], np.int32) == expected, device.target.arch


def test_shl_keeps_the_low_bits_and_gives_zero_for_a_count_outside_the_width_on_every_device() -> None:
    values = np.array(U64, np.uint64)
    left, count = np.meshgrid(values, np.arange(-2, 70, dtype=np.int32), indexing="ij")
    left, count = left.ravel(), count.ravel()
    expected = [_wrap(int(v) << int(c), 64, False) if 0 <= c < 64 else 0 for v, c in zip(left, count, strict=True)]
    for device in krn.devices():
        assert _run(shl_u64, device, [left, count], np.uint64) == expected, device.target.arch


def test_casts_keep_the_low_bits_of_the_target_type_on_every_device() -> None:
    a = np.array(U64, np.uint64)
    for device in krn.devices():
        assert _run(cast_u64_u8, device, [a], np.uint8) == [int(v) % 256 for v in a], device.target.arch
    b = np.array(I32, np.int32)
    for device in krn.devices():
        assert _run(cast_i32_u16, device, [b], np.uint16) == [int(v) % 65536 for v in b], device.target.arch


def test_max_and_min_over_two_and_three_operands_on_every_device() -> None:
    a, b = _pairs(I32, np.int32)
    c = np.resize(np.array(I32, np.int32), a.size)
    maxima = [max(int(x), int(y), int(z)) for x, y, z in zip(a, b, c, strict=True)]
    minima = [min(int(x), int(y)) for x, y in zip(a, b, strict=True)]
    for device in krn.devices():
        assert _run(max3_i32, device, [a, b, c], np.int32) == maxima, device.target.arch
        assert _run(builtin_min_i32, device, [a, b], np.int32) == minima, device.target.arch
    p, q = _pairs(U64, np.uint64)
    smallest = [min(int(x), int(y)) for x, y in zip(p, q, strict=True)]
    for device in krn.devices():
        assert _run(min_u64, device, [p, q], np.uint64) == smallest, device.target.arch


def test_max_and_saturating_add_on_packed_lanes_match_each_lane_on_every_device() -> None:
    words = np.array([0x00000000, 0xFFFFFFFF, 0x80FF7F01, 0x7F80FF00, 0x01020304, 0xFE01807F], np.uint32)
    left, right = np.meshgrid(words, words, indexing="ij")
    left, right = left.ravel(), right.ravel()

    def lanes(word: int, width: int, signed: bool) -> list[int]:
        return [_wrap((word >> (lane * width)) & ((1 << width) - 1), width, signed) for lane in range(32 // width)]

    def pack(values: list[int], width: int) -> int:
        return sum((v & ((1 << width) - 1)) << (lane * width) for lane, v in enumerate(values))

    expected_max = [
        pack([max(x, y) for x, y in zip(lanes(int(p), 8, False), lanes(int(q), 8, False), strict=True)], 8)
        for p, q in zip(left, right, strict=True)
    ]
    expected_sat = [
        pack(
            [max(-128, min(127, x + y)) for x, y in zip(lanes(int(p), 8, True), lanes(int(q), 8, True), strict=True)], 8
        )
        for p, q in zip(left, right, strict=True)
    ]
    for device in krn.devices():
        assert _run(max_u8x4, device, [left, right], np.uint32) == expected_max, device.target.arch
        assert _run(sat_add_i8x4, device, [left, right], np.uint32) == expected_sat, device.target.arch


def test_pack_and_unpack_read_the_lanes_back_on_every_device() -> None:
    lane_values = np.array([0, 1, 127, 128, 254, 255], np.uint8)
    a, b, c, d = (np.resize(np.roll(lane_values, shift), 36) for shift in (0, 1, 2, 3))
    expected = [int(w) | (int(x) << 8) | (int(y) << 16) | (int(z) << 24) for w, x, y, z in zip(a, b, c, d, strict=True)]
    for device in krn.devices():
        words = np.zeros(a.size, np.uint32)
        pack_u8x4[device](a, b, c, d, words, launch=Items(words.size))
        assert words.tolist() == expected, device.target.arch
        outs = [np.zeros(words.size, np.uint8) for _ in range(4)]
        unpack_u8x4[device](words, *outs, launch=Items(words.size))
        for lane, out in enumerate(outs):
            assert out.tolist() == [(int(w) >> (8 * lane)) & 0xFF for w in words], (device.target.arch, lane)


def test_popc_brev_clz_and_ffs_on_every_device() -> None:
    a = np.array(U32, np.uint32)
    wide = np.array(U64, np.uint64)
    popcounts = [bin(int(v)).count("1") for v in a]
    reversed_bits = [int(format(int(v), "032b")[::-1], 2) for v in a]
    leading = [32 - int(v).bit_length() for v in a]
    lowest = [(int(v) & -int(v)).bit_length() if v else 0 for v in wide]
    for device in krn.devices():
        assert _run(popc_u32, device, [a], np.uint32) == popcounts, device.target.arch
        assert _run(brev_u32, device, [a], np.uint32) == reversed_bits, device.target.arch
        assert _run(clz_u32, device, [a], np.uint32) == leading, device.target.arch
        assert _run(ffs_u64, device, [wide], np.uint32) == lowest, device.target.arch


def test_sleep_suspends_and_leaves_the_values_on_every_device() -> None:
    """Apple refuses the sleep by name, with its way out; every other target returns the values after the sleep."""
    a = np.array([0, 1, 1000, 7, 0], np.uint32)
    for device in krn.devices():
        try:
            result = _run(sleep_then_copy, device, [a], np.uint32)
        except TargetError as refused:
            assert isinstance(device.target, Apple), str(refused)
            assert "sleep is not available on apple" in str(refused) and "Instead" in str(refused), str(refused)
        else:
            assert not isinstance(device.target, Apple), device.target.arch
            assert result == a.tolist(), device.target.arch
