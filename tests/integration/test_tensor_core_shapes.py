import ml_dtypes
import numpy as np
import pytest

import krn
from krn import block, empty, kernel, pipelined, struct, zeros
from krn import types as T
from krn.compiler.dtypes import as_dtype
from krn.errors import CaptureError
from krn.facts.targets import NV, Dtype
from krn.runtime.host import Device

HOST = {Dtype.F16: np.float16, Dtype.BF16: ml_dtypes.bfloat16, Dtype.F32: np.float32}
REALIZED = (Dtype.F16, Dtype.BF16, Dtype.F32)
FOLDED = {
    Dtype.F8E4M3FN: ml_dtypes.float8_e4m3fn,
    Dtype.F8E5M2: ml_dtypes.float8_e5m2,
    Dtype.F4E2M1: ml_dtypes.float4_e2m1fn,
}
REFUSED = {
    Dtype.F64: (np.float64, "f64|float64"),
}
SHAPES = ((1, 1, 1), (16, 8, 16), (17, 9, 19), (32, 32, 32), (33, 31, 47), (64, 64, 64), (65, 130, 33))


@struct
class Tiling:
    bm: int = 64
    bn: int = 64
    bk: int = 16


@kernel
def tile_product(t: Tiling, a, b):
    c = empty((a.shape[0], b.shape[1]), dtype=T.f32)
    rows, cols = block.tile(t.bm, t.bn)
    acc = zeros(T.f32, t.bm, t.bn)
    for ks in pipelined(a.shape[1], t.bk):
        acc = a[rows, ks].mma(b[ks, cols], acc)
    c[rows, cols] = acc
    return c


@kernel
def operator_product(t: Tiling, a, b):
    c = empty((a.shape[0], b.shape[1]), dtype=T.f32)
    rows, cols = block.tile(t.bm, t.bn)
    acc = zeros(T.f32, t.bm, t.bn)
    for ks in pipelined(a.shape[1], t.bk):
        acc += a[rows, ks] @ b[ks, cols]
    c[rows, cols] = acc
    return c


@kernel
def integer_product(t: Tiling, a, b):
    c = empty((a.shape[0], b.shape[1]), dtype=T.i32)
    rows, cols = block.tile(t.bm, t.bn)
    acc = zeros(T.i32, t.bm, t.bn)
    for ks in pipelined(a.shape[1], t.bk):
        acc += a[rows, ks] @ b[ks, cols]
    c[rows, cols] = acc
    return c


@kernel
def half_accumulated_product(t: Tiling, a, b):
    c = empty((a.shape[0], b.shape[1]), dtype=T.f16)
    rows, cols = block.tile(t.bm, t.bn)
    acc = zeros(T.f16, t.bm, t.bn)
    for ks in pipelined(a.shape[1], t.bk):
        acc = a[rows, ks].mma(b[ks, cols], acc)
    c[rows, cols] = acc
    return c


def integers(seed: int, shape: tuple[int, int], dtype: type) -> np.ndarray:
    return np.random.default_rng(seed).integers(-3, 4, size=shape).astype(dtype)


def takes_the_unit(device: Device, dtype: Dtype) -> bool:
    """Whether the printer forms this product's blocks on the device, on NVIDIA from sm_80 on: a declared pair, or else
    the first declared float that holds every value of the operands, to which they convert unchanged."""
    target = device.target
    declared = [unit for unit in REALIZED if (unit, unit, Dtype.F32) in target.tensor_core]
    holds = any(as_dtype(getattr(T, unit)).holds(as_dtype(getattr(T, dtype))) for unit in declared)
    if (dtype, dtype, Dtype.F32) not in target.tensor_core and not holds:
        return False
    return not isinstance(target, NV) or target.sm >= 80


def test_realized_operands_multiply_exactly_at_every_shape_and_tile_on_every_device() -> None:
    for device in krn.devices():
        with device:
            for dtype in REALIZED:
                for seed, (m, n, k) in enumerate(SHAPES):
                    a = integers(seed, (m, k), HOST[dtype])
                    b = integers(seed + 100, (k, n), HOST[dtype])
                    want = (a.astype(np.int64) @ b.astype(np.int64)).astype(np.float32)
                    x, y = krn.tensor(a, device=device), krn.tensor(b, device=device)
                    for product in (tile_product, operator_product):
                        out = product(Tiling(), x, y).numpy()
                        np.testing.assert_array_equal(out, want, err_msg=f"{dtype} {m}x{k} @ {k}x{n} on {device}")


def test_the_route_reads_the_unit_where_the_target_declares_it_and_the_fold_elsewhere() -> None:
    for device in krn.devices():
        for dtype in REALIZED:
            x = krn.tensor(integers(1, (64, 64), HOST[dtype]), device=device)
            rows = [row for row in tile_product.explain(Tiling(), x, x).decisions if row[0].startswith("dot")]
            assert len(rows) == 1, rows
            _, route, reason = rows[0]
            if takes_the_unit(device, dtype):
                assert route == "mma", (device.target.arch, dtype, reason)
            else:
                assert route == "fma" and reason, (device.target.arch, dtype, route)


def test_narrow_float_operands_multiply_exactly_on_the_unit_through_a_type_that_holds_them() -> None:
    for device in krn.devices():
        with device:
            for dtype, host in FOLDED.items():
                a, b = integers(7, (33, 47), host), integers(107, (47, 17), host)
                want = (a.astype(np.int64) @ b.astype(np.int64)).astype(np.float32)
                x, y = krn.tensor(a, device=device), krn.tensor(b, device=device)
                (_, route, reason), *rest = [
                    row for row in operator_product.explain(Tiling(), x, y).decisions if row[0].startswith("dot")
                ]
                assert not rest and route == ("mma" if takes_the_unit(device, dtype) else "fma"), (dtype, route, rest)
                assert route == "mma" or reason, (device.target.arch, dtype)
                out = operator_product(Tiling(), x, y).numpy()
                np.testing.assert_array_equal(out, want, err_msg=f"{dtype} on {device}")


def test_integer_products_accumulate_in_int32_and_wrap_on_every_device() -> None:
    for device in krn.devices():
        with device:
            for dtype, bound in ((np.int8, 128), (np.int32, 2**20)):
                a = np.random.default_rng(11).integers(-bound, bound, size=(33, 47)).astype(dtype)
                b = np.random.default_rng(12).integers(-bound, bound, size=(47, 17)).astype(dtype)
                want = a.astype(np.int32) @ b.astype(np.int32)
                out = integer_product(Tiling(), krn.tensor(a, device=device), krn.tensor(b, device=device)).numpy()
                np.testing.assert_array_equal(out, want, err_msg=f"{dtype} on {device}")


def test_an_integer_product_with_a_float_accumulator_is_refused_by_name_on_every_device() -> None:
    for device in krn.devices():
        with device:
            x = krn.tensor(integers(4, (32, 32), np.int8), device=device)
            try:
                operator_product(Tiling(), x, x)
            except CaptureError as refusal:
                assert "the product is i32" in str(refusal), (device.target.arch, str(refusal))
            else:
                raise AssertionError(f"an int8 product with a float32 accumulator ran on {device}")


def test_float64_operands_are_refused_by_name_on_every_device() -> None:
    for device in krn.devices():
        with device:
            for dtype, (host, name) in REFUSED.items():
                x = krn.tensor(integers(2, (32, 32), host), device=device)
                try:
                    operator_product(Tiling(), x, x)
                except CaptureError as refusal:
                    assert any(part in str(refusal) for part in name.split("|")), (
                        device.target.arch,
                        dtype,
                        str(refusal),
                    )
                else:
                    raise AssertionError(f"{dtype} operands ran on {device}, but the product does not realize them")


def test_a_half_accumulator_is_refused_by_name_on_every_device() -> None:
    for device in krn.devices():
        with device:
            x = krn.tensor(integers(3, (64, 64), np.float16), device=device)
            try:
                half_accumulated_product(Tiling(), x, x)
            except CaptureError as refusal:
                assert "f32" in str(refusal) or "float32" in str(refusal), (device.target.arch, str(refusal))
            else:
                raise AssertionError(f"a float16 accumulator ran on {device}; the unit accumulates in float32")


@struct
class DeepTiling:
    bm: int = 64
    bn: int = 64
    bk: int = 32


PAIRED = {
    "e4m3": ml_dtypes.float8_e4m3fn,
    "e5m2": ml_dtypes.float8_e5m2,
    "e3m2": ml_dtypes.float6_e3m2fn,
    "e2m3": ml_dtypes.float6_e2m3fn,
    "e2m1": ml_dtypes.float4_e2m1fn,
}
PAIRS = (
    ("e4m3", "e4m3"),
    ("e5m2", "e5m2"),
    ("e4m3", "e5m2"),
    ("e3m2", "e3m2"),
    ("e2m3", "e2m3"),
    ("e2m1", "e2m1"),
    ("e4m3", "e2m1"),
    ("e5m2", "e3m2"),
    ("e2m3", "e2m1"),
)
TOKENS = {
    "e4m3": Dtype.F8E4M3FN,
    "e5m2": Dtype.F8E5M2,
    "e3m2": Dtype.F6E3M2,
    "e2m3": Dtype.F6E2M3,
    "e2m1": Dtype.F4E2M1,
}


def named_instruction(device: Device, left: str, right: str) -> str | None:
    """What the explanation of a pair's product should name: the pair's own instruction where the device declares the
    pair, the float16 instruction where it takes the pair through float16, and nothing where it has neither."""
    lhs, rhs = TOKENS[left], TOKENS[right]
    if (lhs, rhs, Dtype.F32) in device.target.tensor_core:
        return device.target.matrix_instruction(lhs, rhs)
    return ".f16.f16." if device.target.matrix_instruction(Dtype.F16, Dtype.F16) is not None else None


@pytest.mark.parametrize(("left", "right"), PAIRS, ids=[f"{left}-{right}" for left, right in PAIRS])
def test_narrow_floats_in_every_pairing_multiply_exactly_and_name_the_instruction_a_target_declares(
    left: str, right: str
) -> None:
    """A product of two narrow floats, 32 of k a step, gives the exact product of its stored values on every device.

    Where the device declares the pair in its matrix unit, its explanation names the instruction that multiplies it as
    stored, and where it takes the pair through float16, the float16 instruction."""
    lefts = integers(21, (70, 96), PAIRED[left])
    rights = integers(22, (96, 66), PAIRED[right])
    want = (lefts.astype(np.int64) @ rights.astype(np.int64)).astype(np.float32)
    for device in krn.devices():
        with device:
            x, y = krn.tensor(lefts, device=device), krn.tensor(rights, device=device)
            out = operator_product(DeepTiling(), x, y).numpy()
            np.testing.assert_array_equal(out, want, err_msg=f"{left} by {right} on {device}")
            said = operator_product.explain(DeepTiling(), x, y).decisions
            named = [why for _, what, why in said if what.startswith("instruction of the dot")]
            if (expected := named_instruction(device, left, right)) is not None:
                assert len(named) == 1 and expected in named[0], (device.target.arch, left, right, named)


def test_a_consumer_blackwell_multiplies_a_pair_with_a_byte_of_e4m3_or_e5m2_in_its_faster_block_scaled_form() -> None:
    """On the RTX 5080 `kind::mxf8f6f4` with both scales 1 runs at twice the rate of `kind::f8f6f4` for every pairing
    with a byte of e4m3 or e5m2 (485 against 244 TFLOPS of raw instructions) and at the same rate for 6 and 4-bit
    pairs, which keep the plain form; the products are the same exact ones, which the test above checks on the
    device."""
    for device in krn.devices():
        target = device.target
        if not isinstance(target, NV) or not target.f8f6f4:
            continue
        for left, right in PAIRS:
            text = target.matrix_instruction(TOKENS[left], TOKENS[right])
            assert text is not None
            assert (".block_scale" in text) == (left in ("e4m3", "e5m2") or right in ("e4m3", "e5m2")), (left, right)
            assert (".kind::f8f6f4." in text) == (".block_scale" not in text), (left, right, text)
