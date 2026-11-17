"""Integers with a scale on every device `krn.devices()` lists: integer codes and one power of two a block.

`quantize_integers` writes `i8`, `i16` or `i32` codes of a float vector and an e8m0 scale for each block, where a block
is one value, a row or a tile, or the whole vector by the length of the scales array; `dequantize` reads them back as
it reads MX codes. The scale of a block is 2 to the floor of log2 of its largest magnitude, less the bits of a code
after its sign and its first bit, so that magnitude uses every bit. The codes and the scales are checked bit for bit
against the same rule in NumPy's float64, written here without krn, and the decisions of the rule each have a case: a
tie rounds to the even code, a value that rounds past the type is held at its top, a block of zeros takes the scale 1,
a block holding a NaN reads back as NaNs, and a scale stops at the least normal float32."""

import ml_dtypes
import numpy as np
import pytest

import krn
from krn import Items
from krn.frontend.block_scaling import dequantize, quantize_integers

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
