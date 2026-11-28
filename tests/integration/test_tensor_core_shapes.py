"""Products through the public tile product, on every device `krn.devices()` lists, against NumPy.

Float operands (float16, bfloat16 and float32 with a float32 accumulator, and the fp8 and fp4 formats, which fold
exactly into float32) are multiplied on whole tiles and at ragged edges (shapes of 1, 16, 17, 33, 47, 64, 65 and 130).
The
inputs are integers from -3 to 3, so every product and partial sum is an integer below 2**24 that float32 holds
exactly, and the result must equal the integer product bit for bit. Integer operands accumulate in int32 and wrap, as
the integer arithmetic rule says: the integer check uses operands whose products overflow int32. The route is read from
`explain()`: `mma` where the target's matrix unit multiplies the pair (`Target.tensor_core`, from sm_80 on NVIDIA, where
the printer forms its m16n8k16 blocks), and `fma` with the reason otherwise. An fp8, fp4 or integer operand takes the
explained `fma` fold where the unit does not take it: a fold with exact semantics is used, never a silent downgrade
(manager ruling, 2026-11-13, D4). Float64 has no exact fold and a half accumulator has none either, so both are refused
by name, and the refusal is asserted. The PTX shapes no printer forms (fp8 and fp4 m16n8k32, integer and b1, tf32) are
not declared. The float64 pair is declared for the DMMA printer, which the planner does not route yet, so no test here
reads it.
"""

import ml_dtypes
import numpy as np

import krn
from krn import Const, block, empty, kernel, pipelined, struct, zeros
from krn import types as T
from krn.errors import CaptureError
from krn.facts.targets import NV, Dtype
from krn.runtime.host import Device

HOST = {Dtype.F16: np.float16, Dtype.BF16: ml_dtypes.bfloat16, Dtype.F32: np.float32}
REALIZED = (Dtype.F16, Dtype.BF16, Dtype.F32)
FOLDED = {  # operands exact in float32 with exact products: the explained fma fold where the unit does not take them
    Dtype.F8E4M3FN: ml_dtypes.float8_e4m3fn,
    Dtype.F8E5M2: ml_dtypes.float8_e5m2,
    Dtype.F4E2M1: ml_dtypes.float4_e2m1fn,
}
REFUSED = {  # no exact fold: the refusal names the operand type
    Dtype.F64: (np.float64, "f64|float64"),
}
SHAPES = ((1, 1, 1), (16, 8, 16), (17, 9, 19), (32, 32, 32), (33, 31, 47), (64, 64, 64), (65, 130, 33))


@struct
class Tiling:
    bm: Const[int] = 64
    bn: Const[int] = 64
    bk: Const[int] = 16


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
    """Whether the printer forms this pair's blocks on the device: a declared pair, on NVIDIA from sm_80 on."""
    target = device.target
    if (dtype, dtype, Dtype.F32) not in target.tensor_core:
        return False
    return not isinstance(target, NV) or target.sm >= 80


def test_realized_operands_multiply_exactly_at_every_shape_and_tile_on_every_device() -> None:
    for device in krn.devices():
        for dtype in REALIZED:
            for seed, (m, n, k) in enumerate(SHAPES):
                a = integers(seed, (m, k), HOST[dtype])
                b = integers(seed + 100, (k, n), HOST[dtype])
                want = (a.astype(np.int64) @ b.astype(np.int64)).astype(np.float32)
                x, y = krn.tensor(a, device=device), krn.tensor(b, device=device)
                for product in (tile_product, operator_product):
                    out = product[device](Tiling(), x, y).numpy()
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


def test_operands_with_an_exact_fold_take_the_fold_and_multiply_exactly_on_every_device() -> None:
    for device in krn.devices():
        for dtype, host in FOLDED.items():
            a = integers(7, (33, 47), host)
            b = integers(107, (47, 17), host)
            want = (a.astype(np.int64) @ b.astype(np.int64)).astype(np.float32)
            x, y = krn.tensor(a, device=device), krn.tensor(b, device=device)
            rows = [row for row in operator_product.explain(Tiling(), x, y).decisions if row[0].startswith("dot")]
            assert len(rows) == 1, rows
            _, route, reason = rows[0]
            assert route == ("mma" if takes_the_unit(device, dtype) else "fma"), (device.target.arch, dtype, reason)
            if route == "fma":
                assert reason, (device.target.arch, dtype)
            out = operator_product[device](Tiling(), x, y).numpy()
            np.testing.assert_array_equal(out, want, err_msg=f"{dtype} on {device}")


def test_integer_products_accumulate_in_int32_and_wrap_on_every_device() -> None:
    for device in krn.devices():
        for dtype, bound in ((np.int8, 128), (np.int32, 2**20)):
            a = np.random.default_rng(11).integers(-bound, bound, size=(33, 47)).astype(dtype)
            b = np.random.default_rng(12).integers(-bound, bound, size=(47, 17)).astype(dtype)
            want = a.astype(np.int32) @ b.astype(np.int32)
            out = integer_product[device](Tiling(), krn.tensor(a, device=device), krn.tensor(b, device=device)).numpy()
            np.testing.assert_array_equal(out, want, err_msg=f"{dtype} on {device}")


def test_an_integer_product_with_a_float_accumulator_is_refused_by_name_on_every_device() -> None:
    for device in krn.devices():
        x = krn.tensor(integers(4, (32, 32), np.int8), device=device)
        try:
            operator_product[device](Tiling(), x, x)
        except CaptureError as refusal:
            assert "the product is i32" in str(refusal), (device.target.arch, str(refusal))
        else:
            raise AssertionError(f"an int8 product with a float32 accumulator ran on {device}")


def test_float64_operands_are_refused_by_name_on_every_device() -> None:
    for device in krn.devices():
        for dtype, (host, name) in REFUSED.items():
            x = krn.tensor(integers(2, (32, 32), host), device=device)
            try:
                operator_product[device](Tiling(), x, x)
            except CaptureError as refusal:
                assert any(part in str(refusal) for part in name.split("|")), (device.target.arch, dtype, str(refusal))
            else:
                raise AssertionError(f"{dtype} operands ran on {device}, but the product does not realize them")


def test_a_half_accumulator_is_refused_by_name_on_every_device() -> None:
    for device in krn.devices():
        x = krn.tensor(integers(3, (64, 64), np.float16), device=device)
        try:
            half_accumulated_product[device](Tiling(), x, x)
        except CaptureError as refusal:
            assert "f32" in str(refusal) or "float32" in str(refusal), (device.target.arch, str(refusal))
        else:
            raise AssertionError(f"a float16 accumulator ran on {device}; the unit accumulates in float32")
