"""Block-scaled quantization on every device `krn.devices()` lists, bit for bit against exact closed-form references.

Three rounding decisions meet in a block-scaled codec, and each is checked where it decides a code. The MX scale of OCP
MX v1.0 is 2 to the floor of log2 of the block maximum, less the largest exponent of E2M1 (2), so a maximum just under a
power of two takes the lower scale and its elements saturate at 6. An element rounds to the nearest E2M1 code, ties to
the even mantissa, and saturates. The NVFP4 scale is the nearest E4M3 value to (maximum / 6) / tensor scale, ties to the
even mantissa. The references use exact fractions, and the float32 operations in the order the kernels perform them,
and they are written here without krn. `test_narrow_formats.py` checks these codecs on random blocks; this file checks
their decisions on the exact cases. The CEIL scale rounding is not in krn: `ScaleRounding` and the scale_rounding
field were removed (manager ruling, 2026-11-13) because no codec read them; the gap is open until a format-to-codec
route exists.
"""

import itertools
from fractions import Fraction

import ml_dtypes
import numpy as np

import krn
from krn import Items, items, kernel, math
from krn.frontend.block_scaling import dequantize, dequantize_nvfp4, mapped, quantize, quantize_nvfp4

E2M1 = ml_dtypes.float4_e2m1fn
E4M3 = ml_dtypes.float8_e4m3fn
E8M0 = ml_dtypes.float8_e8m0fnu


def e2m1_magnitude(code: int) -> Fraction:
    """The magnitude of a 3-bit E2M1 code, OCP MX v1.0: exponent 0 is subnormal, mantissa * 0.5; else
    (1 + m / 2) 2^(e - 1)."""
    exponent, mantissa = (code >> 1) & 3, code & 1
    return Fraction(mantissa, 2) if exponent == 0 else (1 + Fraction(mantissa, 2)) * Fraction(2) ** (exponent - 1)


def e4m3_magnitude(code: int) -> Fraction:
    """The value of a positive finite E4M3FN code: exponent 0 is subnormal, mantissa / 8 * 2^-6; else
    (1 + m / 8) 2^(e - 7)."""
    exponent, mantissa = code >> 3, code & 7
    return Fraction(mantissa, 8) / 64 if exponent == 0 else (1 + Fraction(mantissa, 8)) * Fraction(2) ** (exponent - 7)


E2M1_MAGNITUDES = tuple(e2m1_magnitude(code) for code in range(8))
E4M3_MAGNITUDES = tuple(e4m3_magnitude(code) for code in range(127))  # code 127 is NaN


def e2m1_value(code: int) -> float:
    """The float value of a 4-bit E2M1 code; code 8 is -0.0."""
    magnitude = float(E2M1_MAGNITUDES[code & 7])
    return -magnitude if code & 8 else magnitude


def nearest(magnitudes: tuple[Fraction, ...], value: Fraction) -> int:
    """The index of the magnitude nearest to `value` in a sorted grid whose index is the code, ties to the even
    index."""
    distances = [abs(value - magnitude) for magnitude in magnitudes]
    best = min(distances)
    return min((i for i, distance in enumerate(distances) if distance == best), key=lambda i: (i % 2, i))


def e2m1_code(x: np.float32) -> int:
    """The E2M1 code of a float32 value: nearest, ties to even, saturated at 6, and the sign bit set for a negative
    zero, as the kernels round it."""
    return nearest(E2M1_MAGNITUDES, Fraction(abs(float(x)))) | (8 if np.signbit(x) else 0)


def e8m0_codes(exponents: np.ndarray) -> np.ndarray:
    return (exponents + 127).astype(np.uint8)


def mx_exponent(amax: np.float32) -> int:
    """The MX shared exponent of a positive float32 maximum: floor(log2 amax) - 2, read from its binary exponent."""
    return int(np.frexp(amax)[1]) - 1 - 2


def mx_reference(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The E8M0 codes and the E2M1 codes of `x` in blocks of 32, each element divided by its block's power-of-two
    scale."""
    blocks = x.reshape(-1, 32)
    exponents = np.array([mx_exponent(np.max(np.abs(block))) for block in blocks], np.int64)
    scaled = blocks * np.exp2(-exponents.astype(np.float64)).astype(np.float32)[:, None]
    codes = np.array([e2m1_code(value) for value in scaled.reshape(-1)], np.uint8)
    return e8m0_codes(exponents), codes


def test_every_e2m1_code_round_trips_through_the_mx_codec_at_every_scale_on_every_device() -> None:
    codes = np.tile(np.arange(16, dtype=np.uint8), 4)  # every code twice in each block of 32, code 8 (-0) included
    for exponent in (-5, -1, 0, 4, 9):
        x = np.array([e2m1_value(code) for code in codes.tolist()], np.float32) * np.float32(2.0**exponent)
        for device in krn.devices():
            out_codes, out_scales = np.zeros(x.size, E2M1), np.zeros(2, E8M0)
            quantize[device](x, out_codes, out_scales, launch=Items(2))
            what = (exponent, device.target.arch)
            assert np.array_equal(out_codes.view(np.uint8), codes), what
            assert np.array_equal(out_scales.view(np.uint8), np.full(2, 127 + exponent, np.uint8)), what
            out = np.zeros(x.size, np.float32)
            dequantize[device](out_codes, out_scales, out, launch=Items(x.size))
            assert np.array_equal(out.view(np.uint32), x.view(np.uint32)), what


def midpoint_blocks() -> np.ndarray:
    """Blocks whose maximum is in [4, 8) so every block takes scale 1: each midpoint between neighbouring E2M1
    magnitudes, the float32 neighbours of each midpoint, the grid values, saturating values past 6, and their
    negatives."""
    grid = np.array([float(m) for m in E2M1_MAGNITUDES], np.float32)
    mids = np.array([float((a + b) / 2) for a, b in itertools.pairwise(E2M1_MAGNITUDES)], np.float32)
    up, down = np.nextafter(mids, np.float32(np.inf)), np.nextafter(mids, np.float32(-np.inf))
    saturating = np.array([6.5, 7.0, 7.5, np.nextafter(np.float32(8), np.float32(0))], np.float32)
    values = np.concatenate([grid, mids, up, down, saturating])
    values = np.concatenate([values, -values])
    values = np.concatenate([values, np.full(-values.size % 31, 6.0, np.float32)])
    chunks = values.reshape(-1, 31)
    return np.concatenate([np.full((chunks.shape[0], 1), 6.0, np.float32), chunks], axis=1).reshape(-1)


def test_every_midpoint_rounds_to_the_even_code_through_the_mx_codec_on_every_device() -> None:
    x = midpoint_blocks()
    want_scales, want_codes = mx_reference(x)
    assert np.all(want_scales == 127), "every block of the tie cases takes scale 1"
    for device in krn.devices():
        out_codes, out_scales = np.zeros(x.size, E2M1), np.zeros(want_scales.size, E8M0)
        quantize[device](x, out_codes, out_scales, launch=Items(out_scales.size))
        what = device.target.arch
        assert np.array_equal(out_scales.view(np.uint8), want_scales), what
        assert np.array_equal(out_codes.view(np.uint8), want_codes), what


def test_floor_scales_and_saturation_on_exact_block_maxima_on_every_device() -> None:
    rng = np.random.default_rng(5)
    maxima = []
    for k in range(-6, 7):
        base = np.float32(2.0**k)
        below_two = np.nextafter(np.float32(2) * base, np.float32(0))  # the largest float32 under 2^(k+1)
        maxima += [base, below_two, np.float32(1.5) * base, np.float32(6) * base, np.float32(7.5) * base]
    maxima = np.array(maxima, np.float32)
    x = (rng.uniform(-1, 1, (maxima.size, 32)).astype(np.float32) * maxima[:, None]).astype(np.float32)
    x[:, 0] = maxima * np.where(rng.integers(0, 2, maxima.size) == 0, 1, -1).astype(np.float32)
    want_scales, want_codes = mx_reference(x.reshape(-1))
    for device in krn.devices():
        out_codes, out_scales = np.zeros(x.size, E2M1), np.zeros(maxima.size, E8M0)
        quantize[device](x.reshape(-1), out_codes, out_scales, launch=Items(out_scales.size))
        what = device.target.arch
        assert np.array_equal(out_scales.view(np.uint8), want_scales), what
        assert np.array_equal(out_codes.view(np.uint8), want_codes), what


def nvfp4_reference(x: np.ndarray, tensor_scale: np.float32) -> tuple[np.ndarray, np.ndarray]:
    """The E4M3 scale codes and the E2M1 element codes of NVFP4 over blocks of 16. The scale is the E4M3 value
    nearest to (maximum / 6) / tensor scale, computed in float32; an element is x / (scale * tensor scale), rounded
    to E2M1, and a block whose scale is zero has elements zero."""
    scale_codes, element_codes = [], []
    for block in x.reshape(-1, 16):
        stored = np.float32(np.float32(np.max(np.abs(block)) / np.float32(6)) / tensor_scale)
        code = nearest(E4M3_MAGNITUDES, Fraction(float(stored)))
        scale_codes.append(code)
        divisor = np.float32(np.float32(float(E4M3_MAGNITUDES[code])) * tensor_scale)
        for value in block:
            element = np.float32(value) / divisor if divisor != 0 else np.float32(0)
            element_codes.append(e2m1_code(element))
    return np.array(scale_codes, np.uint8), np.array(element_codes, np.uint8)


def nvfp4_blocks(tensor_scale: np.float32) -> np.ndarray:
    """Blocks of 16 whose maximum is exactly 6 times an E4M3 value, a midpoint between two E4M3 values (a tie), or
    the float32 neighbours of a midpoint, so the scale is an exact E4M3 value or a rounding decision; and one zero
    block."""
    values = [E4M3_MAGNITUDES[code] for code in range(1, 125)]
    mids = [float((a + b) / 2) for a, b in itertools.pairwise(values)]
    exact = [float(v) for v in values]
    maxima = np.array(
        [6 * v * float(tensor_scale) for v in exact + mids]
        + [float(np.nextafter(np.float32(6 * m * float(tensor_scale)), np.float32(np.inf))) for m in mids]
        + [float(np.nextafter(np.float32(6 * m * float(tensor_scale)), np.float32(0))) for m in mids],
        np.float32,
    )
    rng = np.random.default_rng(7)
    body = rng.uniform(-1, 1, (maxima.size, 16)).astype(np.float32) * maxima[:, None]
    body[:, 0] = maxima
    blocks = np.concatenate([body, np.zeros((1, 16), np.float32)])
    return blocks.reshape(-1)


def test_nvfp4_scales_round_to_the_nearest_e4m3_on_every_tie_and_neighbour_on_every_device() -> None:
    tensor_scale = np.float32(0.25)
    x = nvfp4_blocks(tensor_scale)
    want_scales, want_codes = nvfp4_reference(x, tensor_scale)
    assert want_scales[-1] == 0, "the zero block takes scale zero"
    for device in krn.devices():
        out_codes, out_scales = np.zeros(x.size, E2M1), np.zeros(want_scales.size, E4M3)
        quantize_nvfp4[device](x, out_codes, out_scales, tensor_scale, launch=Items(out_scales.size))
        what = device.target.arch
        assert np.array_equal(out_scales.view(np.uint8), want_scales), what
        assert np.array_equal(out_codes.view(np.uint8), want_codes), what
        out = np.zeros(x.size, np.float32)
        dequantize_nvfp4[device](out_codes, out_scales, tensor_scale, out, launch=Items(x.size))
        stored = np.repeat(np.array([float(E4M3_MAGNITUDES[c]) for c in want_scales.tolist()]), 16)
        want = np.array([e2m1_value(c) for c in want_codes.tolist()]) * stored * float(tensor_scale)
        assert np.array_equal(out.astype(np.float64), want), what


@kernel
def curved(x):
    return math.tanh(x)


@kernel
def curved_each(x, out) -> None:
    for i in items(x.shape[0]):
        out[i] = curved(x[i])


@kernel
def curved_blocks(codes, scales, out, out_scales) -> None:
    mapped(curved, codes, scales, out, out_scales)


def stepped(device: krn.host.Device, codes: np.ndarray, scales: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """MX codes and scales of tanh of an MX vector by 3 launches, of the dtype and shape of the operands."""
    held = np.zeros(codes.size, np.float32)
    dequantize[device](codes, scales, held, launch=Items(codes.size))
    results = np.zeros_like(held)
    curved_each[device](held, results)
    want, want_scales = np.zeros_like(codes), np.zeros_like(scales)
    quantize[device](results, want, want_scales, launch=Items(scales.size))
    return want, want_scales


def test_a_function_of_an_mx_vector_is_its_3_steps_fused_and_keeps_the_format_on_every_device() -> None:
    # tanh is below 1 whatever the scale of its operands, so every block takes a new scale, none above 1
    rng = np.random.default_rng(5)
    values = (rng.standard_normal((48, 32)) * np.exp2(rng.uniform(-8, 4, (48, 1)))).astype(np.float32).reshape(-1)
    for elem in (E4M3, ml_dtypes.float8_e5m2, ml_dtypes.float6_e2m3fn, ml_dtypes.float6_e3m2fn, E2M1):
        for device in krn.devices():
            codes, scales = np.zeros(values.size, elem), np.zeros(48, E8M0)
            quantize[device](values, codes, scales, launch=Items(48))
            want, want_scales = stepped(device, codes, scales)
            out, out_scales = np.zeros_like(codes), np.zeros_like(scales)
            curved_blocks[device](codes, scales, out, out_scales, launch=Items(48))
            same = (out.tobytes(), out_scales.tobytes()) == (want.tobytes(), want_scales.tobytes())
            assert same and (out_scales.astype(np.float32) <= 1.0).all(), (elem.__name__, device.target.arch)
