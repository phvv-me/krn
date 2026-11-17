"""Block-scaled operands (MXFP4, NVFP4 and MXFP8) on every device `krn.devices()` lists, against the OCP MX v1.0
closed form.

No block-scaled product is built: the matrix unit that takes a block scale (`Target.scaled`, sm_100a, sm_103a, sm_120a,
sm_121a, sm_107a) has no krn printer, and `QTile.mma` was removed on 2026-11-12 (roadmap #quant-products). A block scale
is not part of an element tile's type, so a plain `@` on E2M1 or E4M3 element tiles multiplies their unscaled values, as
the fold of the element formats does. A block-scaled product, when it is built, takes the scales as separate arguments;
until then the `@` on element tiles never applies a scale. What runs for block-scaled operands is the composed route,
which the public API states: `dequantize` (or `dequantize_nvfp4`) turns the codes and scales into float32 values, and a
float32 product multiplies them. Each element is a 4-bit E2M1 code read by its closed form, each block of 32 (MX) or
16 (NVFP4) consecutive values along K carries one power-of-two scale, and the operands are chosen so that every product
and every partial sum is exact in float32, so the device product equals the float64 reference bit for bit.
"""

import ml_dtypes
import numpy as np

import krn
from krn import Const, Items, block, empty, kernel, pipelined, struct, zeros
from krn import types as T
from krn.frontend.block_scaling import dequantize, dequantize_nvfp4

M, K, N = 32, 64, 32
MX_BLOCK, NV_BLOCK = 32, 16
E2M1 = ml_dtypes.float4_e2m1fn


@struct
class Tiling:
    bm: Const[int] = 32
    bn: Const[int] = 32
    bk: Const[int] = 32


@kernel
def product(t: Tiling, a, b):
    c = empty((a.shape[0], b.shape[1]), dtype=T.f32)
    rows, cols = block.tile(t.bm, t.bn)
    acc = zeros(T.f32, t.bm, t.bn)
    for ks in pipelined(a.shape[1], t.bk):
        acc += a[rows, ks] @ b[ks, cols]
    c[rows, cols] = acc
    return c


def e2m1_value(code: int) -> float:
    """The value of a 4-bit E2M1 code in the OCP MX v1.0 closed form: bit 3 is the sign, bits 2 and 1 the exponent
    with bias 1, bit 0 the mantissa. Exponent 0 is subnormal, with value mantissa * 0.5; any other gives
    (1 + m / 2) 2^(e - 1)."""
    sign = -1.0 if code & 8 else 1.0
    exponent, mantissa = (code >> 1) & 3, code & 1
    magnitude = mantissa * 0.5 if exponent == 0 else (1 + mantissa / 2) * 2.0 ** (exponent - 1)
    return sign * magnitude


def decoded(codes: np.ndarray, exponents: np.ndarray, block_size: int) -> np.ndarray:
    """The float64 value of each code times 2 to the exponent of its block along the last axis."""
    values = np.array([e2m1_value(code) for code in codes.reshape(-1).tolist()], np.float64).reshape(codes.shape)
    return values * np.exp2(np.repeat(exponents, block_size, axis=1))


def random_codes(rng: np.random.Generator, shape: tuple[int, int]) -> np.ndarray:
    """Every 4-bit code, one to a byte, the byte the code (the value of the low nibble)."""
    return rng.integers(0, 16, size=shape, dtype=np.uint8)


def random_exponents(rng: np.random.Generator, shape: tuple[int, int]) -> np.ndarray:
    return rng.integers(-1, 2, size=shape).astype(np.int64)


def as_e8m0(exponents: np.ndarray) -> np.ndarray:
    return (exponents + 127).astype(np.uint8).view(ml_dtypes.float8_e8m0fnu)


def as_e4m3(exponents: np.ndarray) -> np.ndarray:
    return np.exp2(exponents.astype(np.float64)).astype(np.float32).astype(ml_dtypes.float8_e4m3fn)


def test_a_plain_product_of_element_tiles_multiplies_their_unscaled_values_on_every_device() -> None:
    rng = np.random.default_rng(1)
    for dtype in (E2M1, ml_dtypes.float8_e4m3fn):
        a = rng.integers(-3, 4, size=(M, K)).astype(dtype)
        b = rng.integers(-3, 4, size=(K, N)).astype(dtype)
        want = (a.astype(np.float64) @ b.astype(np.float64)).astype(np.float32)
        for device in krn.devices():
            out = product[device](Tiling(), krn.tensor(a, device=device), krn.tensor(b, device=device)).numpy()
            np.testing.assert_array_equal(out, want, err_msg=f"{dtype} on {device}")


def test_the_composed_mx_product_matches_the_closed_form_exactly_on_every_device() -> None:
    rng = np.random.default_rng(2)
    a_codes, a_exponents = random_codes(rng, (M, K)), random_exponents(rng, (M, K // MX_BLOCK))
    bt_codes, bt_exponents = random_codes(rng, (N, K)), random_exponents(rng, (N, K // MX_BLOCK))
    a_want = decoded(a_codes, a_exponents, MX_BLOCK)
    b_want = decoded(bt_codes, bt_exponents, MX_BLOCK).T
    want = a_want @ b_want
    for device in krn.devices():
        a_values = np.zeros(M * K, np.float32)
        dequantize[device](
            a_codes.reshape(-1).view(E2M1), as_e8m0(a_exponents).reshape(-1), a_values, launch=Items(M * K)
        )
        np.testing.assert_array_equal(a_values.reshape(M, K).astype(np.float64), a_want, err_msg=device.target.arch)
        b_values = np.zeros(N * K, np.float32)
        dequantize[device](
            bt_codes.reshape(-1).view(E2M1), as_e8m0(bt_exponents).reshape(-1), b_values, launch=Items(N * K)
        )
        b = np.ascontiguousarray(b_values.reshape(N, K).T)
        out = product[device](
            Tiling(), krn.tensor(a_values.reshape(M, K), device=device), krn.tensor(b, device=device)
        ).numpy()
        np.testing.assert_array_equal(out, want.astype(np.float32), err_msg=f"MXFP4 product on {device.target.arch}")


def test_the_composed_nvfp4_product_matches_the_closed_form_exactly_on_every_device() -> None:
    rng = np.random.default_rng(3)
    tensor_scale = np.float32(0.5)
    a_codes, a_exponents = random_codes(rng, (M, K)), random_exponents(rng, (M, K // NV_BLOCK))
    bt_codes, bt_exponents = random_codes(rng, (N, K)), random_exponents(rng, (N, K // NV_BLOCK))
    a_want = decoded(a_codes, a_exponents, NV_BLOCK) * float(tensor_scale)
    b_want = (decoded(bt_codes, bt_exponents, NV_BLOCK) * float(tensor_scale)).T
    want = a_want @ b_want
    for device in krn.devices():
        a_values = np.zeros(M * K, np.float32)
        dequantize_nvfp4[device](
            a_codes.reshape(-1).view(E2M1),
            as_e4m3(a_exponents).reshape(-1),
            tensor_scale,
            a_values,
            launch=Items(M * K),
        )
        np.testing.assert_array_equal(a_values.reshape(M, K).astype(np.float64), a_want, err_msg=device.target.arch)
        b_values = np.zeros(N * K, np.float32)
        dequantize_nvfp4[device](
            bt_codes.reshape(-1).view(E2M1),
            as_e4m3(bt_exponents).reshape(-1),
            tensor_scale,
            b_values,
            launch=Items(N * K),
        )
        b = np.ascontiguousarray(b_values.reshape(N, K).T)
        out = product[device](
            Tiling(), krn.tensor(a_values.reshape(M, K), device=device), krn.tensor(b, device=device)
        ).numpy()
        np.testing.assert_array_equal(out, want.astype(np.float32), err_msg=f"NVFP4 product on {device.target.arch}")
