"""Integers with a scale on every device `krn.devices()` lists: integer codes and one power of two a block.

`quantize_integers` writes `i8`, `i16` or `i32` codes of a float vector and an e8m0 scale for each block, where a block
is one value, a row or a tile, or the whole vector by the length of the scales array; `dequantize` reads them back as
it reads MX codes. The scale of a block is 2 to the floor of log2 of its largest magnitude, less the bits of a code
after its sign and its first bit, so that magnitude uses every bit. The codes and the scales are checked bit for bit
against the same rule in NumPy's float64, written here without krn, and the decisions of the rule each have a case: a
tie rounds to the even code, a value that rounds past the type is held at its top, a block of zeros takes the scale 1,
a block holding a NaN reads back as NaNs, and a scale stops at the least normal float32.

`scaled_product` and `scaled_sum` are the arithmetic that carries the scale. A product is checked exactly, as
fractions, in codes of twice the bits; a sum is checked against its rule in Python integers (the coarser scale,
the finer codes rounded to it) and held to half of that scale against the exact sum.

`quantize_affine` and `dequantize_affine` are the form of int8 inference: a float32 scale and an integer zero point
a block, so that a value is scale * (code - zero). The codes, the scales and the zero points are checked bit for
bit against the same rule in NumPy's float32."""

from fractions import Fraction

import ml_dtypes
import numpy as np
import pytest

import krn
from krn import Items
from krn.frontend.block_scaling import (
    dequantize,
    dequantize_affine,
    quantize_affine,
    quantize_integers,
    scaled_product,
    scaled_sum,
)

E8M0 = ml_dtypes.float8_e8m0fnu
COUNT = 64
NAN_SCALE = 255  # the e8m0 code of a NaN


def scaled(x: np.ndarray, block: int, dtype: type[np.signedinteger]) -> tuple[np.ndarray, np.ndarray]:
    """The codes of shape (n,) and the e8m0 exponents of shape (n // block,) that the rule gives a float32 vector `x`
    of shape (n,) without a NaN."""
    digits = np.iinfo(dtype).bits - 2
    groups = x.reshape(-1, block).astype(np.float64)
    largest = np.abs(groups).max(axis=1)
    exponents = np.zeros(largest.shape, np.int64)
    exponents[largest > 0] = np.floor(np.log2(largest[largest > 0])).astype(np.int64) - digits
    exponents = np.clip(exponents, -126, 127)
    top = float(np.nextafter(np.float32(2.0 ** (digits + 1)), np.float32(0.0)))
    whole = np.clip(np.rint(groups / np.exp2(exponents.astype(np.float64))[:, None]), -top, top)
    return whole.astype(dtype).reshape(-1), exponents


def launched(
    device: krn.host.Device, x: np.ndarray, block: int, dtype: type[np.signedinteger]
) -> tuple[np.ndarray, ...]:
    """The codes, the scales and the values read back of `x` on a device, for blocks of `block` values."""
    codes, scales, back = np.zeros(x.size, dtype), np.zeros(x.size // block, E8M0), np.zeros(x.size, np.float32)
    quantize_integers[device](x, codes, scales, launch=Items(scales.size))
    dequantize[device](codes, scales, back, launch=Items(x.size))
    return codes, scales, back


@pytest.mark.parametrize("dtype", [np.int8, np.int16, np.int32], ids=["i8", "i16", "i32"])
@pytest.mark.parametrize("block", [1, 8, COUNT], ids=["a value", "a row", "the vector"])
def test_integer_codes_and_their_block_scales_follow_the_rule_bit_for_bit_on_every_device(
    dtype: type[np.signedinteger], block: int
) -> None:
    rng = np.random.default_rng(11)
    x = (rng.standard_normal(COUNT) * 10.0 ** rng.uniform(-3, 3, COUNT)).astype(np.float32)
    want, exponents = scaled(x, block, dtype)
    restored = (want.astype(np.float64) * np.repeat(np.exp2(exponents.astype(np.float64)), block)).astype(np.float32)
    for device in krn.devices():
        codes, scales, back = launched(device, x, block, dtype)
        assert np.array_equal(codes, want), device.target.arch
        assert np.array_equal(scales.view(np.uint8), (exponents + 127).astype(np.uint8)), device.target.arch
        assert np.array_equal(back, restored), device.target.arch
        # a value is within half of its block's scale of what is read back, since no value of this sample is held
        half = np.repeat(np.exp2(exponents.astype(np.float64)), block) / 2
        assert np.all(np.abs(back.astype(np.float64) - x) <= half), device.target.arch


def test_a_tie_rounds_to_the_even_code_and_a_value_past_the_type_is_held_at_its_top_on_every_device() -> None:
    # the largest magnitude, 127.6, gives an i8 block the scale 1: 2.5 and 3.5 are ties, and 127.6 rounds to 128
    x = np.array([2.5, 3.5, -2.5, -0.5, 127.6, -127.6, 100.4, 0.0], np.float32)
    for device in krn.devices():
        codes, scales, back = launched(device, x, 8, np.int8)
        assert codes.tolist() == [2, 4, -2, 0, 127, -127, 100, 0], (device.target.arch, codes)
        assert scales.view(np.uint8).tolist() == [127], (device.target.arch, scales)
        assert back.tolist() == [2.0, 4.0, -2.0, 0.0, 127.0, -127.0, 100.0, 0.0], (device.target.arch, back)


def test_a_block_of_zeros_takes_the_scale_one_and_a_nan_block_reads_back_as_nans_on_every_device() -> None:
    x = np.array([0.0, -0.0, 0.0, 0.0, 1.0, np.nan, -3.0, 2.0, 5.0, -6.0, 7.0, 8.0], np.float32)
    for device in krn.devices():
        codes, scales, back = launched(device, x, 4, np.int16)
        assert scales.view(np.uint8).tolist() == [127, NAN_SCALE, 127 + 3 - 14], (device.target.arch, scales)
        assert not codes[:8].any() and codes[8:].tolist() == [5 << 11, -6 << 11, 7 << 11, 8 << 11], device.target.arch
        assert not back[:4].any() and np.isnan(back[4:8]).all(), (device.target.arch, back)
        assert back[8:].tolist() == [5.0, -6.0, 7.0, 8.0], (device.target.arch, back)


def test_a_scale_stops_at_the_ends_of_its_format_on_every_device() -> None:
    # 2**-120 in an i32 block asks for the exponent -150, below the least scale the kernel writes, 2**-126
    x = np.array([2.0**-120, 2.0**-121, 0.0, -(2.0**-120)], np.float32)
    for device in krn.devices():
        codes, scales, back = launched(device, x, 4, np.int32)
        assert scales.view(np.uint8).tolist() == [1], (device.target.arch, scales)
        assert codes.tolist() == [64, 32, 0, -64], (device.target.arch, codes)
        assert np.array_equal(back, x), (device.target.arch, back)


def exact_values(codes: np.ndarray, scales: np.ndarray, block: int) -> list[Fraction]:
    """Each value a vector of codes of shape (n,) holds with the scales of shape (n // block,), as an exact fraction."""
    exponents = np.repeat(scales.view(np.uint8).astype(np.int64) - 127, block)
    return [Fraction(int(code)) * Fraction(2) ** int(exponent) for code, exponent in zip(codes, exponents, strict=True)]


def moved(code: int, places: int) -> int:
    """`code` over 2**places, rounded to the nearest whole number with a tie to the even one."""
    if places == 0:
        return code
    whole = code >> places
    rest, half = code - (whole << places), 1 << (places - 1)
    return whole + int(rest > half or (rest == half and whole % 2 != 0))


def operands(device: krn.host.Device, block: int) -> tuple[np.ndarray, ...]:
    """The i16 codes and the scales of 2 seeded float vectors on a device, for blocks of `block` values."""
    rng = np.random.default_rng(13)
    held = []
    for _ in range(2):
        x = (rng.standard_normal(COUNT) * 10.0 ** rng.uniform(-2, 2, COUNT)).astype(np.float32)
        codes, scales, _ = launched(device, x, block, np.int16)
        held += [codes, scales]
    return tuple(held)


@pytest.mark.parametrize("block", [1, 8, COUNT], ids=["a value", "a row", "the vector"])
def test_the_product_of_scaled_integers_is_exact_in_codes_of_twice_the_bits_on_every_device(block: int) -> None:
    for device in krn.devices():
        a, a_scales, b, b_scales = operands(device, block)
        codes, scales = np.zeros(COUNT, np.int32), np.zeros(COUNT // block, E8M0)
        scaled_product[device](a, a_scales, b, b_scales, codes, scales, launch=Items(scales.size))
        both = zip(exact_values(a, a_scales, block), exact_values(b, b_scales, block), strict=True)
        assert exact_values(codes, scales, block) == [left * right for left, right in both], device.target.arch


@pytest.mark.parametrize("block", [1, 8, COUNT], ids=["a value", "a row", "the vector"])
def test_the_sum_of_scaled_integers_takes_the_coarser_scale_and_rounds_the_finer_codes_on_every_device(
    block: int,
) -> None:
    for device in krn.devices():
        a, a_scales, b, b_scales = operands(device, block)
        codes, scales = np.zeros(COUNT, np.int32), np.zeros(COUNT // block, E8M0)
        scaled_sum[device](a, a_scales, b, b_scales, codes, scales, launch=Items(scales.size))
        first = np.repeat(a_scales.view(np.uint8).astype(np.int64), block)
        second = np.repeat(b_scales.view(np.uint8).astype(np.int64), block)
        coarse = np.maximum(first, second)
        want = [
            moved(int(a[i]), int(coarse[i] - first[i])) + moved(int(b[i]), int(coarse[i] - second[i]))
            for i in range(COUNT)
        ]
        assert codes.tolist() == want, device.target.arch
        assert np.array_equal(scales.view(np.uint8), coarse[::block].astype(np.uint8)), device.target.arch
        # the sum is within half of the coarser scale of the exact sum of the 2 values
        sums = zip(exact_values(a, a_scales, block), exact_values(b, b_scales, block), strict=True)
        errors = [abs(got - (x + y)) for got, (x, y) in zip(exact_values(codes, scales, block), sums, strict=True)]
        assert all(error * 2 <= Fraction(2) ** int(e - 127) for error, e in zip(errors, coarse, strict=True))


def test_a_nan_block_stays_one_through_the_product_and_the_sum_on_every_device() -> None:
    x = np.array([1.0, np.nan, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], np.float32)
    y = np.arange(1, 9, dtype=np.float32)
    for device in krn.devices():
        a, a_scales, _ = launched(device, x, 4, np.int16)
        b, b_scales, _ = launched(device, y, 4, np.int16)
        for combined in (scaled_product, scaled_sum):
            codes, scales, back = np.zeros(8, np.int32), np.zeros(2, E8M0), np.zeros(8, np.float32)
            combined[device](a, a_scales, b, b_scales, codes, scales, launch=Items(2))
            dequantize[device](codes, scales, back, launch=Items(8))
            assert scales.view(np.uint8)[0] == NAN_SCALE and np.isnan(back[:4]).all(), (device.target.arch, back)
            assert np.isfinite(back[4:]).all(), (device.target.arch, back)


def affine(x: np.ndarray, block: int, dtype: type[np.integer]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The codes of shape (n,), the float32 scales and the int32 zero points of shape (n // block,) that the affine
    rule gives a float32 vector `x` of shape (n,) without a NaN, in the float32 operations the kernel performs."""
    single = np.float32
    bottom, top = single(np.iinfo(dtype).min), single(np.iinfo(dtype).max)
    groups = x.reshape(-1, block)
    low, high = np.minimum(groups.min(axis=1), single(0)), np.maximum(groups.max(axis=1), single(0))
    scale = np.where(high > low, (high - low) / (top - bottom), single(1)).astype(single)
    zero = np.clip(np.rint(bottom - low / scale), bottom, top).astype(single)
    codes = np.clip(np.rint(groups / scale[:, None]) + zero[:, None], bottom, top)
    return codes.astype(dtype).reshape(-1), scale, zero.astype(np.int32)


@pytest.mark.parametrize("dtype", [np.int8, np.uint8, np.int16, np.uint16], ids=["i8", "u8", "i16", "u16"])
@pytest.mark.parametrize("block", [1, 8, COUNT], ids=["a value", "a row", "the vector"])
def test_affine_codes_scales_and_zero_points_follow_the_rule_bit_for_bit_on_every_device(
    dtype: type[np.integer], block: int
) -> None:
    rng = np.random.default_rng(19)
    x = (rng.standard_normal(COUNT) * 3.0 + 1.5).astype(np.float32)  # a range that is not centered on zero
    x[:4] = [0.0, 7.25, -2.5, 0.125]
    want, want_scales, want_zeros = affine(x, block, dtype)
    for device in krn.devices():
        codes, scales = np.zeros(COUNT, dtype), np.zeros(COUNT // block, np.float32)
        zeros, back = np.zeros(COUNT // block, np.int32), np.zeros(COUNT, np.float32)
        quantize_affine[device](x, codes, scales, zeros, launch=Items(scales.size))
        dequantize_affine[device](codes, scales, zeros, back, launch=Items(COUNT))
        assert np.array_equal(codes, want), device.target.arch
        assert np.array_equal(scales, want_scales) and np.array_equal(zeros, want_zeros), device.target.arch
        # a value is within half a scale of what is read back, with a part in 2**20 for the float32 product
        each = np.repeat(scales, block).astype(np.float64)
        assert np.all(np.abs(back.astype(np.float64) - x) <= each * (0.5 + 2.0**-20)), device.target.arch
        assert np.array_equal(back[x == 0.0], x[x == 0.0]), device.target.arch  # zero is a code, so it is exact


def test_an_affine_block_of_zeros_takes_the_scale_one_and_a_nan_block_reads_back_as_nans_on_every_device() -> None:
    x = np.array([0.0, 0.0, 0.0, 0.0, 1.0, np.nan, -3.0, 2.0, 5.0, 6.0, 7.0, 260.0], np.float32)
    for device in krn.devices():
        codes, scales = np.zeros(12, np.uint8), np.zeros(3, np.float32)
        zeros, back = np.zeros(3, np.int32), np.zeros(12, np.float32)
        quantize_affine[device](x, codes, scales, zeros, launch=Items(3))
        dequantize_affine[device](codes, scales, zeros, back, launch=Items(12))
        assert scales[0] == 1.0 and np.isnan(scales[1]) and scales[2] == np.float32(260.0) / np.float32(255.0)
        assert zeros.tolist() == [0, 0, 0] and not codes[:8].any(), (device.target.arch, zeros, codes)
        assert not back[:4].any() and np.isnan(back[4:8]).all(), (device.target.arch, back)
        assert codes[8:].tolist() == [5, 6, 7, 255] and back[11] == 260.0, (device.target.arch, codes, back)
