import re

import ml_dtypes
import numpy as np
import pytest

import krn
from krn import Items, Tensor, block, empty, kernel, pipelined, struct, zeros
from krn import types as T
from krn.errors import TargetError
from krn.facts.targets import Dtype
from krn.frontend.block_scaling import dequantize, dequantize_nvfp4
from krn.quantization import E8M0
from tests.bench.common.py.block_products import SUMMED, ScaledPlan, product_plan, scaled_product
from tests.bench.common.py.product_panels import prepare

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
# the element of each MX format the bench packs, at one e8m0 scale for each 32 of k
MX_FORMATS = {"mxfp4": Dtype.F4E2M1, "mxfp6": Dtype.F6E2M3, "mxfp8": Dtype.F8E4M3FN}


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


def refusal(arch: str) -> str:
    """The head of the error that refuses a block-scaled product on a target whose unit has no scaled instruction."""
    return re.escape(f"a block-scaled product is not available on {arch}: the matrix unit of {arch} has no")


def instructions(*arguments: Tensor) -> list[str]:
    """The instructions `explain` names for the dots of the bench's `scaled_product` on these arguments."""
    said = scaled_product.explain(*arguments).decisions
    return [why for _, what, why in said if what.startswith("instruction of the dot")]


def assert_within(out: np.ndarray, want: np.ndarray, bound: np.ndarray, where: str) -> None:
    error = np.abs(out.astype(np.float64) - want)
    worst = np.unravel_index(np.argmax(error - bound), error.shape)
    assert np.all(error <= bound), f"{where}: {error[worst]:.3g} past {bound[worst]:.3g}"


@pytest.mark.parametrize("name", MX_ELEMENTS)
def test_the_bench_mx_product_matches_the_decoded_product_through_the_unit_where_it_scales_it_and_is_refused_elsewhere(
    name: str,
) -> None:
    element, dtype = MX_ELEMENTS[name]
    rng = np.random.default_rng(4)
    # two tiles of rows, and a group of `SUMMED` runs of k followed by a ragged group of two
    rows, depth, cols = 128, (SUMMED + 2) * MX_BLOCK, 64
    a, w = (finite_codes(rng, element, (extent, depth)) for extent in (rows, cols))
    a_exponents, w_exponents = (rng.integers(-8, 9, size=(extent, depth // MX_BLOCK)) for extent in (rows, cols))
    a_values = a.astype(np.float64) * np.exp2(np.repeat(a_exponents, MX_BLOCK, axis=1))
    w_values = w.astype(np.float64) * np.exp2(np.repeat(w_exponents, MX_BLOCK, axis=1))
    # every product is exact in f32, so a sum of `depth` of them in any order and either rounding is off by at most
    # `depth` steps of 2^-23 of the sum of their magnitudes
    bound = depth * 2.0**-23 * (np.abs(a_values) @ np.abs(w_values).T)
    for device in krn.devices():
        with device:
            operands = (a, as_e8m0(a_exponents), w, as_e8m0(w_exponents))
            args = [krn.tensor(x, device=device) for x in operands]
            out = krn.empty((rows, cols), dtype=T.f32, device=device)
            arch = device.target.arch
            if (form := device.target.matrix_scaled(dtype, dtype, E8M0, MX_BLOCK)) is None:
                with pytest.raises(TargetError, match=refusal(arch)):
                    scaled_product(*args, out)
                continue
            scaled_product(*args, out)
            assert_within(out.numpy(), a_values @ w_values.T, bound, f"{name} on {arch}")
            named = instructions(*args, out)
            assert len(named) == 1 and named[0].startswith(form.text), (arch, named)


@pytest.mark.parametrize("fmt", MX_FORMATS)
def test_the_bench_plan_takes_the_unit_where_it_scales_mx_panels_and_refuses_codes_under_8_bits_elsewhere(
    fmt: str,
) -> None:
    """Elsewhere 8-bit codes are decoded; codes under 8 bits run on the instruction or are refused by why, never
    decoded: a card without the instruction names the cards with it, and a card with it names the form its kernel does
    not take yet (a symmetric panel read from one triangle) and what to plan instead."""
    rng = np.random.default_rng(5)
    # a partial tile on each side and a partial last block of k
    a, b = rng.standard_normal((96, 200), np.float32), rng.standard_normal((200, 72), np.float32)
    (left, right), operands, _ = prepare(fmt, (a, b))
    left, right = left.astype(np.float64), right.astype(np.float64)
    bound = a.shape[1] * 2.0**-23 * (np.abs(left) @ np.abs(right))
    for device in krn.devices():
        with device:
            arch = device.target.arch
            form = device.target.matrix_scaled(MX_FORMATS[fmt], MX_FORMATS[fmt], E8M0, MX_BLOCK)
            if form is None and fmt != "mxfp8":
                refused = rf"is not available on {arch}: the matrix unit of {arch} has no block-scaled instruction"
                with pytest.raises(TargetError, match=rf"{refused}.* never decoded\. Instead: run it on .*sm_120a"):
                    product_plan(operands, a.shape, b.shape, device)
                continue
            if fmt != "mxfp8":
                taken = rf"is not available on {arch}: the matrix unit of {arch} multiplies .* codes with their block "
                untaken = r"scales, but the bench's kernel of it does not take a symmetric panel read from one triangle"
                instead = r" yet, .* never decoded\. Instead: store both triangles"
                with pytest.raises(TargetError, match=taken + untaken + instead):
                    product_plan(operands, a.shape, b.shape, device, symmetric=True)
            _, plan, _ = product_plan(operands, a.shape, b.shape, device)
            assert_within(plan().numpy(), left @ right, bound, f"{fmt} on {arch}")
            if form is None:
                assert not isinstance(plan, ScaledPlan), arch
                continue
            assert isinstance(plan, ScaledPlan), arch
            named = instructions(plan.panels[0], plan.scales[0], plan.panels[1], plan.scales[1], plan.out)
            assert len(named) == 1 and named[0].startswith(form.text), (arch, named)


def test_a_long_bench_mx_product_keeps_terms_below_the_last_bit_of_its_total_where_the_unit_sums_toward_zero() -> None:
    """The first run of k puts 2^10 in every total, and each later run adds 0.75 of the total's last bit. A unit that
    rounds its sum toward zero, as the RTX 5080's does, drops each such term from a running total; partial sums of
    `SUMMED` runs drop at most the `SUMMED - 1` terms that share the first run's group."""
    steps, extent = 256, 64
    a, w = (np.zeros((extent, steps * MX_BLOCK), E2M1) for _ in range(2))
    a[:, ::MX_BLOCK], a[:, 0], w[:, ::MX_BLOCK] = 1.5, 1.0, 1.0
    exponents = np.full((extent, steps), -7)
    exponents[:, 0] = 5
    term = 1.5 * 2.0**-14
    want = 2.0**10 + (steps - 1) * term
    for device in krn.devices():
        with device:
            args = [krn.tensor(x, device=device) for x in (a, as_e8m0(exponents), w, as_e8m0(exponents))]
            out = krn.empty((extent, extent), dtype=T.f32, device=device)
            if device.target.matrix_scaled(Dtype.F4E2M1, Dtype.F4E2M1, E8M0, MX_BLOCK) is None:
                with pytest.raises(TargetError, match=refusal(device.target.arch)):
                    scaled_product(*args, out)
                continue
            scaled_product(*args, out)
            error = np.abs(out.numpy().astype(np.float64) - want)
            assert np.all(error <= (SUMMED - 1) * term), (device.target.arch, error.max() / term)
