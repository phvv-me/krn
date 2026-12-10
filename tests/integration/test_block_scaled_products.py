import ml_dtypes
import numpy as np
import pytest

import krn
from krn import Items, block, empty, kernel, pipelined, struct, zeros
from krn import types as T
from krn.errors import TargetError
from krn.facts.targets import Dtype
from krn.frontend.block_scaling import dequantize, dequantize_nvfp4
from krn.quantization import E8M0

M, K, N = 32, 64, 32
MX_BLOCK = 32
NV_BLOCK = 16
E2M1 = ml_dtypes.float4_e2m1fn
# the elements of MXFP4, MXFP6 and MXFP8 that `kind::mxf8f6f4` multiplies with one e8m0 scale for each 32 of k
MX_ELEMENTS = {
    "e2m1": (E2M1, Dtype.F4E2M1),
    "e2m3": (ml_dtypes.float6_e2m3fn, Dtype.F6E2M3),
    "e3m2": (ml_dtypes.float6_e3m2fn, Dtype.F6E3M2),
    "e4m3": (ml_dtypes.float8_e4m3fn, Dtype.F8E4M3FN),
    "e5m2": (ml_dtypes.float8_e5m2, Dtype.F8E5M2),
}


@struct
class Tiling:
    bm: int = 32
    bn: int = 32
    bk: int = 32


@kernel
def product(t: Tiling, a, b):
    c = empty((a.shape[0], b.shape[1]), dtype=T.f32)
    rows, cols = block.tile(t.bm, t.bn)
    acc = zeros(T.f32, t.bm, t.bn)
    for ks in pipelined(a.shape[1], t.bk):
        acc += a[rows, ks] @ b[ks, cols]
    c[rows, cols] = acc
    return c


@kernel
def scaled_product(a, a_scales, w, w_scales, out, bm=32, bn=32):
    rows, cols = block.tile(bm, bn)
    acc = zeros(T.f32, bm, bn)
    for step in range(a.shape[1] // MX_BLOCK):
        first = T.u32(step)
        ks, runs = first.tile(MX_BLOCK), first.tile(1)
        acc += a[rows, ks].scaled(a_scales[rows, runs]) @ w[cols, ks].scaled(w_scales[cols, runs]).transpose()
    out[rows, cols] = acc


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


def finite_codes(rng: np.random.Generator, element: type[np.generic], shape: tuple[int, int]) -> np.ndarray:
    """Codes drawn evenly from every finite code of `element`, one to a byte."""
    codes = np.arange(1 << ml_dtypes.finfo(element).bits, dtype=np.uint8).view(element)
    return rng.choice(codes[np.isfinite(codes.astype(np.float64))], size=shape)


def test_a_plain_product_of_element_tiles_multiplies_their_unscaled_values_on_every_device() -> None:
    rng = np.random.default_rng(1)
    for dtype in (E2M1, ml_dtypes.float8_e4m3fn):
        a = rng.integers(-3, 4, size=(M, K)).astype(dtype)
        b = rng.integers(-3, 4, size=(K, N)).astype(dtype)
        want = (a.astype(np.float64) @ b.astype(np.float64)).astype(np.float32)
        for device in krn.devices():
            with device:
                out = product(Tiling(), krn.tensor(a, device=device), krn.tensor(b, device=device)).numpy()
                np.testing.assert_array_equal(out, want, err_msg=f"{dtype} on {device}")


def test_the_composed_mx_product_matches_the_closed_form_exactly_on_every_device() -> None:
    rng = np.random.default_rng(2)
    a_codes, a_exponents = random_codes(rng, (M, K)), random_exponents(rng, (M, K // MX_BLOCK))
    bt_codes, bt_exponents = random_codes(rng, (N, K)), random_exponents(rng, (N, K // MX_BLOCK))
    a_want = decoded(a_codes, a_exponents, MX_BLOCK)
    b_want = decoded(bt_codes, bt_exponents, MX_BLOCK).T
    want = a_want @ b_want
    for device in krn.devices():
        with device:
            a_values = np.zeros(M * K, np.float32)
            dequantize(a_codes.reshape(-1).view(E2M1), as_e8m0(a_exponents).reshape(-1), a_values, launch=Items(M * K))
            np.testing.assert_array_equal(a_values.reshape(M, K).astype(np.float64), a_want, err_msg=device.target.arch)
            b_values = np.zeros(N * K, np.float32)
            dequantize(
                bt_codes.reshape(-1).view(E2M1), as_e8m0(bt_exponents).reshape(-1), b_values, launch=Items(N * K)
            )
            b = np.ascontiguousarray(b_values.reshape(N, K).T)
            out = product(
                Tiling(), krn.tensor(a_values.reshape(M, K), device=device), krn.tensor(b, device=device)
            ).numpy()
            np.testing.assert_array_equal(
                out, want.astype(np.float32), err_msg=f"MXFP4 product on {device.target.arch}"
            )


def test_the_composed_nvfp4_product_matches_the_closed_form_exactly_on_every_device() -> None:
    rng = np.random.default_rng(3)
    tensor_scale = np.float32(0.5)
    a_codes, a_exponents = random_codes(rng, (M, K)), random_exponents(rng, (M, K // NV_BLOCK))
    bt_codes, bt_exponents = random_codes(rng, (N, K)), random_exponents(rng, (N, K // NV_BLOCK))
    a_want = decoded(a_codes, a_exponents, NV_BLOCK) * float(tensor_scale)
    b_want = (decoded(bt_codes, bt_exponents, NV_BLOCK) * float(tensor_scale)).T
    want = a_want @ b_want
    for device in krn.devices():
        with device:
            a_values = np.zeros(M * K, np.float32)
            dequantize_nvfp4(
                a_codes.reshape(-1).view(E2M1),
                as_e4m3(a_exponents).reshape(-1),
                tensor_scale,
                a_values,
                launch=Items(M * K),
            )
            np.testing.assert_array_equal(a_values.reshape(M, K).astype(np.float64), a_want, err_msg=device.target.arch)
            b_values = np.zeros(N * K, np.float32)
            dequantize_nvfp4(
                bt_codes.reshape(-1).view(E2M1),
                as_e4m3(bt_exponents).reshape(-1),
                tensor_scale,
                b_values,
                launch=Items(N * K),
            )
            b = np.ascontiguousarray(b_values.reshape(N, K).T)
            out = product(
                Tiling(), krn.tensor(a_values.reshape(M, K), device=device), krn.tensor(b, device=device)
            ).numpy()
            np.testing.assert_array_equal(
                out, want.astype(np.float32), err_msg=f"NVFP4 product on {device.target.arch}"
            )


@pytest.mark.parametrize("name", MX_ELEMENTS)
def test_the_native_mx_product_matches_the_decoded_product_where_the_unit_scales_it_and_is_refused_elsewhere(
    name: str,
) -> None:
    element, dtype = MX_ELEMENTS[name]
    rng = np.random.default_rng(4)
    rows, depth, cols = 2 * M, 2 * K, 2 * N
    a, w = (finite_codes(rng, element, (extent, depth)) for extent in (rows, cols))
    a_exponents, w_exponents = (rng.integers(-8, 9, size=(extent, depth // MX_BLOCK)) for extent in (rows, cols))
    a_values = a.astype(np.float64) * np.exp2(np.repeat(a_exponents, MX_BLOCK, axis=1))
    w_values = w.astype(np.float64) * np.exp2(np.repeat(w_exponents, MX_BLOCK, axis=1))
    want = a_values @ w_values.T
    # every product is exact in f32, so a sum of `depth` of them in any order and either rounding is off by at most
    # `depth` steps of 2^-23 of the sum of their magnitudes
    bound = depth * 2.0**-23 * (np.abs(a_values) @ np.abs(w_values).T)
    for device in krn.devices():
        with device:
            operands = (a, as_e8m0(a_exponents), w, as_e8m0(w_exponents))
            args = [krn.tensor(x, device=device) for x in operands]
            out = krn.empty((rows, cols), dtype=T.f32, device=device)
            if device.target.matrix_scaled(dtype, dtype, E8M0, MX_BLOCK) is None:
                with pytest.raises(TargetError, match="a block-scaled product"):
                    scaled_product(*args, out)
                continue
            scaled_product(*args, out)
            error = np.abs(out.numpy().astype(np.float64) - want)
            worst = np.unravel_index(np.argmax(error - bound), error.shape)
            assert np.all(error <= bound), f"{name} on {device.target.arch}: {error[worst]:.3g} past {bound[worst]:.3g}"
