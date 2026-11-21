"""Narrow formats on every device `krn.devices()` lists, against two references built from the specifications.

Element conversions (F1): every code of fp8, fp6, fp4 and e8m0 decodes to float32 as ml_dtypes decodes it, and float32
values encode as ml_dtypes encodes them after saturation. The inputs cover ties (midpoints of neighbouring codes and
their float32 neighbours), saturation, zeros, infinities, NaN and float32 subnormals. A NaN in a format with no NaN code
becomes its largest positive value, the convention of `krn._internals.nvvm.narrow_floats`, where ml_dtypes gives -0.

Block formats (F2): `krn.quantization.quantize` and `dequantize` give the codes and scales of OCP MX v1.0 (MXFP8,
MXFP6 and MXFP4, one e8m0 scale per 32 values) and NVIDIA's NVFP4 (one E4M3 scale per 16 values under a float32 tensor
scale). Their codes and scales equal the NumPy references bit for bit, and the dequantized values equal the references
exactly. A composed conversion warns on every device, since no target lowers its native instruction yet.
"""

import warnings

import ml_dtypes
import numpy as np
import pytest

import krn
from krn import Items, items, kernel
from krn import types as T
from krn.errors import PerformanceWarning
from krn.facts.targets import NV, Target
from krn.quantization import dequantize, dequantize_nvfp4, quantize, quantize_nvfp4

FORMATS = (
    ml_dtypes.float8_e4m3fn,
    ml_dtypes.float8_e5m2,
    ml_dtypes.float6_e2m3fn,
    ml_dtypes.float6_e3m2fn,
    ml_dtypes.float4_e2m1fn,
    ml_dtypes.float8_e8m0fnu,
    ml_dtypes.float8_e4m3fnuz,
    ml_dtypes.float8_e5m2fnuz,
)
MX_ELEMENTS = FORMATS[:5]
NAMES = {
    ml_dtypes.float8_e4m3fn: "f8e4m3fn",
    ml_dtypes.float8_e5m2: "f8e5m2",
    ml_dtypes.float6_e2m3fn: "f6e2m3",
    ml_dtypes.float6_e3m2fn: "f6e3m2",
    ml_dtypes.float4_e2m1fn: "f4e2m1",
    ml_dtypes.float8_e8m0fnu: "e8m0",
    ml_dtypes.float8_e4m3fnuz: "f8e4m3fnuz",
    ml_dtypes.float8_e5m2fnuz: "f8e5m2fnuz",
}
NAN_FREE = (ml_dtypes.float6_e2m3fn, ml_dtypes.float6_e3m2fn, ml_dtypes.float4_e2m1fn)


def converts_natively(target: Target, name: str) -> bool:
    """Whether PTX ISA 9.5 has a cvt for this format on the target, as fp8 from sm_89 and fp6 and fp4 on sm_100a,
    sm_101a and sm_120a, while krn lists no e8m0 conversion and no instruction takes the FNUZ convention."""
    if not isinstance(target, NV) or name == "e8m0" or name.endswith("fnuz"):
        return False
    return target.sm >= 89 if name.startswith("f8") else target.arch in {"sm_100a", "sm_101a", "sm_120a"}


CODE_COUNTS: dict[type[np.generic], int] = {
    ml_dtypes.float8_e4m3fn: 256,
    ml_dtypes.float8_e5m2: 256,
    ml_dtypes.float6_e2m3fn: 64,
    ml_dtypes.float6_e3m2fn: 64,
    ml_dtypes.float4_e2m1fn: 16,
    ml_dtypes.float8_e8m0fnu: 256,
    ml_dtypes.float8_e4m3fnuz: 256,
    ml_dtypes.float8_e5m2fnuz: 256,
}


@kernel
def decode(codes, out) -> None:
    for i in items(codes.shape[0]):
        out[i] = codes[i].to(T.f32)


@kernel
def encode(x, codes) -> None:
    for i in items(x.shape[0]):
        codes[i] = x[i].to(codes.dtype)


@kernel
def convert_once(x, codes) -> None:  # its own source line, so its warnings are not shared with `encode`
    for i in items(x.shape[0]):
        codes[i] = x[i].to(codes.dtype)


def _codes(fmt: type[np.generic]) -> np.ndarray:
    """Every code of a format, as its ml_dtypes array of one byte per code."""
    return np.arange(CODE_COUNTS[fmt], dtype=np.uint8).view(fmt)


def _largest(fmt: type[np.generic]) -> np.float32:
    """The largest finite value of the format, read from its codes through ml_dtypes."""
    values = _codes(fmt).astype(np.float32)
    return values[np.isfinite(values)].max()


def _encoded(values: np.ndarray, fmt: type[np.generic]) -> np.ndarray:
    """The float32 value of each float32 input after saturation and round to nearest even, by ml_dtypes; a NaN has no
    code in a format with no NaN, and takes the largest positive value there."""
    largest = _largest(fmt)
    encoded = np.clip(values, -largest, largest).astype(fmt).astype(np.float32)
    if fmt in NAN_FREE:
        encoded[np.isnan(values)] = largest
    return encoded


def _inputs(fmt: type[np.generic], rng: np.random.Generator) -> np.ndarray:
    """Float32 inputs for a format: its positive values and their midpoints with the float32 neighbours of each, the
    specials, the float32 subnormals, and random values across and beyond the format's range."""
    positive = np.unique(np.abs(_codes(fmt).astype(np.float32)))
    positive = positive[np.isfinite(positive)]
    mids = ((positive[:-1].astype(np.float64) + positive[1:]) / 2).astype(np.float32)
    nudged = np.concatenate([np.nextafter(mids, np.inf), np.nextafter(mids, -np.inf)])
    specials = np.array([0.0, -0.0, np.nan, np.inf, -np.inf, 1e-45, 1e38], np.float32)
    subnormal = np.arange(1, 8192, 37, dtype=np.uint32).view(np.float32)
    random = (rng.choice([-1.0, 1.0], 4096) * np.exp2(rng.uniform(-150, 127, 4096))).astype(np.float32)
    base = np.concatenate([positive, mids, nudged, specials, subnormal, random])
    return np.concatenate([base, -base]).astype(np.float32)


def _assert_same_floats(got: np.ndarray, want: np.ndarray, what: tuple[str, str]) -> None:
    """Equal values, bit for bit, with NaN equal to NaN: the signed zeros and the subnormals must match too."""
    nan = np.isnan(want)
    assert np.array_equal(np.isnan(got), nan), what
    mismatch = np.flatnonzero(got[~nan].view(np.uint32) != want[~nan].view(np.uint32))
    assert mismatch.size == 0, (what, got[~nan][mismatch[:4]], want[~nan][mismatch[:4]])


@pytest.mark.receipt(case="reconcile-narrow", level="device")
def test_every_code_decodes_as_ml_dtypes_on_every_device(request: pytest.FixtureRequest) -> None:
    for fmt in FORMATS:
        codes = _codes(fmt)
        want = codes.astype(np.float32)
        for device in krn.devices():
            request.node.user_properties.append(("krn.device", device.target.arch))
            out = np.zeros(codes.size, np.float32)
            decode[device](codes, out, launch=Items(codes.size))
            _assert_same_floats(out, want, (NAMES[fmt], device.target.arch))


@pytest.mark.receipt(case="reconcile-narrow", level="device")
def test_every_float32_value_encodes_as_ml_dtypes_after_saturation_on_every_device(
    request: pytest.FixtureRequest,
) -> None:
    rng = np.random.default_rng(0)
    for fmt in FORMATS:
        values = _inputs(fmt, rng)
        want = _encoded(values, fmt)
        for device in krn.devices():
            request.node.user_properties.append(("krn.device", device.target.arch))
            codes = np.zeros(values.size, fmt)
            encode[device](values, codes, launch=Items(values.size))
            _assert_same_floats(codes.astype(np.float32), want, (NAMES[fmt], device.target.arch))


def _mx_reference(x: np.ndarray, fmt: type[np.generic], block: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The OCP MX v1.0 shared-scale quantization of `x`, one e8m0 scale per `block` values. The scale is
    2^(floor(log2 amax) - emax), with emax the largest exponent of the element format; a block of zeros has scale 1,
    and a block holding a NaN has the NaN scale 0xFF. Elements are x / scale, rounded to nearest even and saturated.
    Returns the element values, the scale codes and the scale values."""
    blocks = x.reshape(-1, block)
    amax = np.max(np.abs(blocks), axis=1)
    nan = np.isnan(amax)
    zero = amax == 0
    emax = int(np.floor(np.log2(_largest(fmt))))
    _, exponent_plus = np.frexp(np.where(nan | zero, np.float32(1), amax))
    exponent = np.where(nan | zero, 0, np.clip(exponent_plus - 1 - emax, -127, 127))
    scale = np.where(nan, np.float32(np.nan), np.exp2(exponent.astype(np.float64)).astype(np.float32))
    codes = np.where(nan, 255, exponent + 127).astype(np.uint8)
    with np.errstate(invalid="ignore"):
        scaled = (blocks / scale[:, None]).astype(np.float32).reshape(-1)
    return _encoded(scaled, fmt), codes, scale


def _mx_inputs(rng: np.random.Generator, blocks: int, block: int) -> np.ndarray:
    """Blocks of random values at varied scales, with an all-zero block, one huge value in another, and a NaN in a
    third."""
    x = (rng.standard_normal((blocks, block)) * np.exp2(rng.uniform(-8, 8, (blocks, 1)))).astype(np.float32)
    x[1] = 0.0
    x[2, rng.integers(block)] = np.float32(3e4)
    x[3, rng.integers(block)] = np.nan
    return x.reshape(-1)


@pytest.mark.receipt(case="reconcile-narrow", level="device")
def test_mx_quantize_and_dequantize_match_the_ocp_reference_on_every_device(request: pytest.FixtureRequest) -> None:
    rng = np.random.default_rng(1)
    for elem in MX_ELEMENTS:
        x = _mx_inputs(rng, 64, 32)
        want_values, want_codes, want_scale = _mx_reference(x, elem, 32)
        for device in krn.devices():
            request.node.user_properties.append(("krn.device", device.target.arch))
            codes = np.zeros(x.size, elem)
            scales = np.zeros(want_scale.size, ml_dtypes.float8_e8m0fnu)
            quantize[device](x, codes, scales, launch=Items(scales.size))
            what = (NAMES[elem], device.target.arch)
            assert np.array_equal(scales.view(np.uint8), want_codes), what
            _assert_same_floats(codes.astype(np.float32), want_values, what)
            out = np.zeros(x.size, np.float32)
            dequantize[device](codes, scales, out, launch=Items(x.size))
            _assert_same_floats(out, want_values * np.repeat(want_scale, 32), what)


def _nvfp4_reference(x: np.ndarray, tensor_scale: np.float32) -> tuple[np.ndarray, np.ndarray]:
    """NVFP4 (NVIDIA): each block of 16 has the E4M3 scale amax / 6 / tensor_scale, rounded to nearest even and
    saturated, and its elements are x / (scale * tensor_scale) in e2m1, with a zero element where the scale is zero.
    Returns the element values and the decoded block scale of each block."""
    blocks = x.reshape(-1, 16)
    amax = np.max(np.abs(blocks), axis=1)
    stored = _encoded(((amax / np.float32(6)) / tensor_scale).astype(np.float32), ml_dtypes.float8_e4m3fn)
    stored = np.where(np.isnan(amax), np.float32(np.nan), stored)
    divisor = (stored * tensor_scale).astype(np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = (blocks / divisor[:, None]).astype(np.float32)
    elements = np.where(divisor[:, None] == 0, np.float32(0), ratio).reshape(-1)
    return _encoded(elements, ml_dtypes.float4_e2m1fn), stored


@pytest.mark.receipt(case="reconcile-narrow", level="device")
def test_nvfp4_quantize_and_dequantize_match_the_nvidia_reference_on_every_device(
    request: pytest.FixtureRequest,
) -> None:
    rng = np.random.default_rng(2)
    x = _mx_inputs(rng, 64, 16)
    tensor_scale = np.float32(np.max(np.abs(x[np.isfinite(x)]))) / np.float32(448 * 6)
    want_values, want_scale = _nvfp4_reference(x, tensor_scale)
    for device in krn.devices():
        request.node.user_properties.append(("krn.device", device.target.arch))
        codes = np.zeros(x.size, ml_dtypes.float4_e2m1fn)
        scales = np.zeros(want_scale.size, ml_dtypes.float8_e4m3fn)
        quantize_nvfp4[device](x, codes, scales, tensor_scale, launch=Items(scales.size))
        what = ("nvfp4", device.target.arch)
        _assert_same_floats(scales.astype(np.float32), want_scale, what)
        _assert_same_floats(codes.astype(np.float32), want_values, what)
        out = np.zeros(x.size, np.float32)
        dequantize_nvfp4[device](codes, scales, tensor_scale, out, launch=Items(x.size))
        _assert_same_floats(out, (want_values * np.repeat(want_scale, 16)) * tensor_scale, what)


@pytest.mark.receipt(case="reconcile-narrow", level="device")
def test_only_a_composed_conversion_warns_naming_its_native_target_on_every_device(
    request: pytest.FixtureRequest,
) -> None:
    """A conversion the target runs natively stays silent, and every other conversion warns with its native target."""
    for device in krn.devices():
        request.node.user_properties.append(("krn.device", device.target.arch))
        for fmt in FORMATS:
            with warnings.catch_warnings(record=True) as seen:
                warnings.simplefilter("always")
                codes = np.zeros(1, fmt)
                convert_once[device](np.ones(1, np.float32), codes, launch=Items(1))
            messages = [str(w.message) for w in seen if issubclass(w.category, PerformanceWarning)]
            named = f"{NAMES[fmt]} on {device.target.arch}"
            composed = [message for message in messages if named in message and "native target is" in message]
            native = converts_natively(device.target, NAMES[fmt])
            assert bool(composed) is not native, (named, native, messages)
