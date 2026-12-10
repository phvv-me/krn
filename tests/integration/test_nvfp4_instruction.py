import ml_dtypes
import numpy as np
import pytest

import krn
from krn import Blocks, Feature, T, kernel, thread
from krn.errors import CaptureError, TargetError
from krn.facts.targets import Dtype
from krn.lang import nv
from krn.quantization import E4M3FN

FACTORS = (0.25, 0.875, 1.125, 1.25, 1.5, 3.0)  # e4m3 scales, most of them no power of two, whose products stay exact
INSTRUCTION = "krn.lang.nv.mma_sync_m16n8k64_mxf4nvf4"


@kernel
def one_block(a, b, c, sa, sb, out) -> None:
    """One warp's product of the 16x64 codes `a` by the 8x64 codes `b`, eight a u32 word along k, scaled by the four
    e4m3 scales of each row of `sa` and `sb`, onto `c`: each lane passes its registers as the instruction lays them."""
    lane = T.u32(thread.index().x)
    g, q = lane // 4, lane % 4
    words = (a[g, q], a[g + 8, q], a[g, q + 4], a[g + 8, q + 4])
    held = (c[g, 2 * q], c[g, 2 * q + 1], c[g + 8, 2 * q], c[g + 8, 2 * q + 1])
    d = nv.mma_sync_m16n8k64_mxf4nvf4(words, (b[g, q], b[g, q + 4]), held, sa[g + 8 * (q % 2)], sb[g])
    out[g, 2 * q] = d[0]
    out[g, 2 * q + 1] = d[1]
    out[g + 8, 2 * q] = d[2]
    out[g + 8, 2 * q + 1] = d[3]


def operands(rng: np.random.Generator, rows: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Codes of both signs and every magnitude as u32 words of eight, their values, the e4m3 scales of each run of 16
    as u32 words of four, and their values."""
    codes = rng.integers(0, 16, (rows, 64), dtype=np.uint8)
    factors = rng.choice(FACTORS, (rows, 4)).astype(ml_dtypes.float8_e4m3fn)
    words = (codes[:, 0::2] | codes[:, 1::2] << 4).view(np.uint32)
    values = codes.view(ml_dtypes.float4_e2m1fn).astype(np.float64)
    return words, values, factors.view(np.uint32).ravel(), factors.astype(np.float64)


def test_the_nvfp4_instruction_is_the_exact_scaled_product_where_the_unit_has_it_and_refused_elsewhere() -> None:
    """A warp that calls NVFP4's block-scaled `mma.sync` with registers loaded as its layout says gets the float64
    product of the scaled codes plus `c`, every sum exact in f32. A device whose matrix unit has no such instruction
    refuses the call by its name."""
    rng = np.random.default_rng(64)
    a, a_values, sa, a_scales = operands(rng, 16)
    b, b_values, sb, b_scales = operands(rng, 8)
    c = rng.integers(-64, 64, (16, 8)).astype(np.float32) / 4
    runs = np.einsum("irk,jrk->ijr", a_values.reshape(16, 4, 16), b_values.reshape(8, 4, 16))
    want = np.einsum("ijr,ir,jr->ij", runs, a_scales, b_scales) + c
    for device in krn.devices():
        with device:
            out = np.zeros((16, 8), np.float32)
            form = device.target.matrix_scaled(Dtype.F4E2M1, Dtype.F4E2M1, E4M3FN, 16)
            if form is None or form.depth != 64:
                with pytest.raises(TargetError, match=f"{INSTRUCTION} is not available on {device.target.arch}"):
                    one_block(a, b, c, sa, sb, out, launch=Blocks(1, threads=32))
                continue
            one_block(a, b, c, sa, sb, out, launch=Blocks(1, threads=32))
            np.testing.assert_array_equal(out, want, err_msg=str(device))


@kernel
def float_registers(x, out) -> None:
    f = x[0]
    d = nv.mma_sync_m16n8k64_mxf4nvf4((f, f, f, f), (f, f), (f, f, f, f), T.u32(0), T.u32(0))
    out[0] = d[0]


def test_a_float_given_for_a_register_word_is_refused_by_its_parameter_on_every_device() -> None:
    """A register tuple takes each item exactly as its declared type, so an f32 where a u32 word stands is refused by
    the parameter's name, never converted."""
    for device in krn.devices():
        with device, pytest.raises(CaptureError, match="cannot use f32 as argument `a` of type u32"):
            float_registers(np.ones(1, np.float32), np.zeros(1, np.float32), launch=Blocks(1, threads=32))


@kernel
def f16_product(x, out) -> None:
    w, z = x[0], T.f32(0)
    d = nv.mma_sync_m16n8k16_f16((w, w, w, w), (w, w), (z, z, z, z))
    out[0] = d[0]


@kernel
def bf16_product(x, out) -> None:
    w, z = x[0], T.f32(0)
    d = nv.mma_sync_m16n8k16_bf16((w, w, w, w), (w, w), (z, z, z, z))
    out[0] = d[0]


@kernel
def s8_product(x, out) -> None:
    w, z = x[0], T.i32(0)
    d = nv.mma_sync_m16n8k32_s8((w, w, w, w), (w, w), (z, z, z, z))
    out[0] = d[0]


@kernel
def f64_product(x, out) -> None:
    v = x[0]
    d = nv.mma_sync_m8n8k4_f64(v, v, (v, v))
    out[0] = d[0]


@pytest.mark.parametrize(
    ("name", "product", "operand", "result"),
    [
        ("mma_sync_m16n8k16_f16", f16_product, np.uint32, np.float32),
        ("mma_sync_m16n8k16_bf16", bf16_product, np.uint32, np.float32),
        ("mma_sync_m16n8k32_s8", s8_product, np.uint32, np.int32),
        ("mma_sync_m8n8k4_f64", f64_product, np.float64, np.float64),
    ],
)
def test_a_register_mma_whose_lowering_is_not_built_is_refused_by_name_on_every_device(
    name, product, operand, result
) -> None:
    """The other register `mma.sync` functions are declared but run nowhere yet: every device refuses each by name, or
    first refuses the f64 operands where it has no float64."""
    for device in krn.devices():
        wide = operand is np.float64 and Feature.FLOAT64 not in device.target.features
        refused = "f64" if wide else f"krn.lang.nv.{name}"
        with device, pytest.raises(TargetError, match=f"{refused} is not available on {device.target.arch}"):
            product(np.ones(1, operand), np.zeros(1, result), launch=Blocks(1, threads=32))
