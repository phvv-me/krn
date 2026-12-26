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
    scaled_sum,
)

E8M0 = ml_dtypes.float8_e8m0fnu
COUNT = 64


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
    with device:
        codes, scales, back = np.zeros(x.size, dtype), np.zeros(x.size // block, E8M0), np.zeros(x.size, np.float32)
        quantize_integers(x, codes, scales, launch=Items(scales.size))
        dequantize(codes, scales, back, launch=Items(x.size))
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
        half = np.repeat(np.exp2(exponents.astype(np.float64)), block) / 2
        assert np.all(np.abs(back.astype(np.float64) - x) <= half), device.target.arch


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
def test_the_sum_of_scaled_integers_takes_the_coarser_scale_and_rounds_the_finer_codes_on_every_device(
    block: int,
) -> None:
    for device in krn.devices():
        with device:
            a, a_scales, b, b_scales = operands(device, block)
            codes, scales = np.zeros(COUNT, np.int32), np.zeros(COUNT // block, E8M0)
            scaled_sum(a, a_scales, b, b_scales, codes, scales, launch=Items(scales.size))
            first = np.repeat(a_scales.view(np.uint8).astype(np.int64), block)
            second = np.repeat(b_scales.view(np.uint8).astype(np.int64), block)
            coarse = np.maximum(first, second)
            want = [
                moved(int(a[i]), int(coarse[i] - first[i])) + moved(int(b[i]), int(coarse[i] - second[i]))
                for i in range(COUNT)
            ]
            assert codes.tolist() == want, device.target.arch
            assert np.array_equal(scales.view(np.uint8), coarse[::block].astype(np.uint8)), device.target.arch
            sums = zip(exact_values(a, a_scales, block), exact_values(b, b_scales, block), strict=True)
            errors = [abs(got - (x + y)) for got, (x, y) in zip(exact_values(codes, scales, block), sums, strict=True)]
            assert all(error * 2 <= Fraction(2) ** int(e - 127) for error, e in zip(errors, coarse, strict=True))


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
    x = (rng.standard_normal(COUNT) * 3.0 + 1.5).astype(np.float32)
    x[:4] = [0.0, 7.25, -2.5, 0.125]
    want, want_scales, want_zeros = affine(x, block, dtype)
    for device in krn.devices():
        with device:
            codes, scales = np.zeros(COUNT, dtype), np.zeros(COUNT // block, np.float32)
            zeros, back = np.zeros(COUNT // block, np.int32), np.zeros(COUNT, np.float32)
            quantize_affine(x, codes, scales, zeros, launch=Items(scales.size))
            dequantize_affine(codes, scales, zeros, back, launch=Items(COUNT))
            assert np.array_equal(codes, want), device.target.arch
            assert np.array_equal(scales, want_scales) and np.array_equal(zeros, want_zeros), device.target.arch
            each = np.repeat(scales, block).astype(np.float64)
            assert np.all(np.abs(back.astype(np.float64) - x) <= each * (0.5 + 2.0**-20)), device.target.arch
            assert np.array_equal(back[x == 0.0], x[x == 0.0]), device.target.arch
