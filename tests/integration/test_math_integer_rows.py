import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

import krn
from krn import Matrix, Vector, items, kernel, math
from krn import types as T
from krn.errors import CaptureError

DTYPES = (np.int8, np.int16, np.int32, np.int64, np.uint8, np.uint16, np.uint32, np.uint64)


@kernel
def one_operand[I: T.Integer](x: Vector[I], out: Vector[I], op: int) -> None:
    for i in items(x):
        if op == 0:
            out[i] = math.floor(x[i])
        elif op == 1:
            out[i] = math.ceil(x[i])
        elif op == 2:
            out[i] = math.trunc(x[i])
        elif op == 3:
            out[i] = math.relu(x[i])
        else:
            out[i] = math.sign(x[i])


@kernel
def two_operands[I: T.Integer](x: Vector[I], y: Vector[I], out: Vector[I], op: int) -> None:
    for i in items(x):
        if op == 0:
            out[i] = math.fmax(x[i], y[i])
        elif op == 1:
            out[i] = math.fmin(x[i], y[i])
        elif op == 2:
            out[i] = math.heaviside(x[i], y[i])
        else:
            out[i] = math.fmod(x[i], y[i])


@kernel
def examined[I: T.Integer](
    x: Vector[I], nan: Vector[T.u1], infinite: Vector[T.u1], finite: Vector[T.u1], negative: Vector[T.u1]
) -> None:
    for i in items(x):
        nan[i] = math.isnan(x[i])
        infinite[i] = math.isinf(x[i])
        finite[i] = math.isfinite(x[i])
        negative[i] = math.signbit(x[i])


@kernel
def flags(x: Vector[T.u1], y: Vector[T.u1], out: Vector[T.u1], finite: Vector[T.u1]) -> None:
    for i in items(x):
        out[i] = math.fmax(math.floor(x[i]), math.sign(y[i]))
        finite[i] = math.isfinite(x[i])


@kernel
def held[F: T.fp](a: Vector[F], b: Vector[F], mean: Vector[F], total: Vector[F], difference: Vector[F]) -> None:
    for i in items(a):
        mean[i] = math.avg(a[i], b[i])
        total[i] = math.saturating_add(a[i], b[i])
        difference[i] = math.saturating_sub(a[i], b[i])


@kernel
def whole_arithmetic[I: T.Integer](x: Vector[I], y: Vector[I], out: Matrix[I]) -> None:
    for i in items(x):
        out[0, i] = math.fdim(x[i], y[i])
        out[1, i] = math.copysign(x[i], y[i])
        out[2, i] = math.fma(x[i], y[i], x[i])


def power_of(label: str, result: str, directory: Path) -> ModuleType:
    """The module of a kernel `out[i] = math.pow(base[i], exponent[i])` over the integer type `label`, into `result`."""
    text = (
        "from krn import Vector, items, kernel, math\n"
        "from krn import types as T\n"
        "\n"
        "\n"
        "@kernel\n"
        f"def power(base: Vector[T.{label}], exponent: Vector[T.{label}], out: Vector[T.{result}]) -> None:\n"
        "    for i in items(base.shape[0]):\n"
        "        out[i] = math.pow(base[i], exponent[i])\n"
    )
    path = directory / f"power_{label}.py"
    path.write_text(text)
    spec = importlib.util.spec_from_file_location(f"krn_integer_rows_power_{label}", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"no loader for the generated kernel {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def operands(dtype: type[np.integer]) -> tuple[np.ndarray, np.ndarray]:
    """The ends of the type, zero and a seeded sample, with divisors of both signs that are never zero."""
    info = np.iinfo(dtype)
    rng = np.random.default_rng(2026)
    sample = rng.integers(info.min // 2, info.max // 2, 400, dtype=dtype)
    x = np.concatenate([np.array([0, 1, info.min, info.max, 7], dtype), sample])
    y = np.concatenate([np.array([3, 1, 2, info.max, 2], dtype), rng.integers(1, 100, 400, dtype=dtype)])
    if info.min < 0:
        y[10:200] = -y[10:200]
    return x, y


@pytest.mark.parametrize("dtype", DTYPES, ids=lambda dtype: dtype.__name__)
def test_a_function_closed_over_the_integers_keeps_the_integer_type_on_every_device(dtype: type[np.integer]) -> None:
    x, y = operands(dtype)
    step = np.where(x < 0, 0, np.where(x > 0, 1, y)).astype(dtype)
    one = [x, x, x, np.maximum(x, 0).astype(dtype), np.sign(x).astype(dtype)]
    two = [np.maximum(x, y), np.minimum(x, y), step, np.fmod(x, y)]
    for device in krn.devices():
        with device:
            for op, want in enumerate(one):
                out = np.zeros_like(x)
                one_operand(x, out, op)
                assert np.array_equal(out, want), (device.target.arch, dtype.__name__, "one operand", op)
            for op, want in enumerate(two):
                out = np.zeros_like(x)
                two_operands(x, y, out, op)
                wrong = np.flatnonzero(out != want)[:3]
                assert wrong.size == 0, (device.target.arch, dtype.__name__, op, x[wrong], y[wrong], out[wrong])
            answers = [np.zeros(x.size, np.bool_) for _ in range(4)]
            examined(x, *answers)
            assert not answers[0].any() and not answers[1].any() and answers[2].all(), (
                device.target.arch,
                dtype.__name__,
            )
            assert np.array_equal(answers[3], x < 0), (device.target.arch, dtype.__name__)


def test_a_one_bit_integer_takes_the_same_rows_on_every_device() -> None:
    x = np.array([False, True, False, True])
    y = np.array([False, False, True, True])
    for device in krn.devices():
        with device:
            out, finite = np.zeros(4, np.bool_), np.zeros(4, np.bool_)
            flags(x, y, out, finite)
            assert np.array_equal(out, x | y) and finite.all(), (device.target.arch, out, finite)


def test_a_float_function_of_an_integer_computes_in_the_float_of_its_width_on_every_device(tmp_path: Path) -> None:
    base = np.array([2, -3, 5, 7], np.int32)
    exponent = np.array([3, 2, 0, -1], np.int32)
    power = power_of("i32", "f32", tmp_path).power
    for device in krn.devices():
        with device:
            out = np.zeros(4, np.float32)
            power(base, exponent, out)
            want = np.power(base.astype(np.float32), exponent.astype(np.float32))
            assert np.allclose(out, want, rtol=1e-6, atol=0), (device.target.arch, out)
            with pytest.raises(OverflowError, match="i32 value is not held exactly by f32"):
                power(np.array([2**24 + 1], np.int32), np.ones(1, np.int32), np.zeros(1, np.float32))


def test_a_wide_integer_converts_to_f64_when_it_is_held_exactly_and_overflows_otherwise_on_every_device(
    tmp_path: Path,
) -> None:
    exact = np.array([0, 1, -3, 2**40, -(2**53)], np.int64)
    ones = np.ones(exact.size, np.int64)
    power = power_of("i64", "f64", tmp_path).power
    for device in krn.devices():
        with device:
            if krn.Feature.FLOAT64 not in device.target.features:
                with pytest.raises(CaptureError, match=r"`pow` of the i64 operand computes in f64"):
                    power(exact, ones, np.zeros(exact.size, np.float64))
                continue
            out = np.zeros(exact.size, np.float64)
            power(exact, ones, out)
            assert np.allclose(out, exact.astype(np.float64), rtol=1e-12, atol=0), (device.target.arch, out)
            with pytest.raises(OverflowError, match="i64 value is not held exactly by f64"):
                power(np.array([2**53 + 1], np.int64), np.ones(1, np.int64), np.zeros(1, np.float64))


@pytest.mark.parametrize("dtype", DTYPES, ids=lambda dtype: dtype.__name__)
def test_a_difference_a_sign_and_a_product_with_a_sum_stay_whole_on_every_device(dtype: type[np.integer]) -> None:
    x, y = operands(dtype)
    with np.errstate(over="ignore"):
        size = np.where(x < 0, (0 - x).astype(dtype), x).astype(dtype)
        wants = [
            np.where(x > y, (x - y).astype(dtype), 0).astype(dtype),
            np.where(y < 0, (0 - size).astype(dtype), size).astype(dtype),
            (x * y + x).astype(dtype),
        ]
    for device in krn.devices():
        with device:
            out = np.zeros((3, x.size), dtype)
            whole_arithmetic(x, y, out)
            for name, got, want in zip(("fdim", "copysign", "fma"), out, wants, strict=True):
                wrong = np.flatnonzero(got != want)[:3]
                assert wrong.size == 0, (device.target.arch, name, x[wrong], y[wrong], got[wrong], want[wrong])


@pytest.mark.parametrize("dtype", [np.float16, np.float32], ids=["f16", "f32"])
def test_the_average_and_the_held_sum_of_floats_stay_inside_the_type_on_every_device(dtype: type[np.floating]) -> None:
    top, least, normal = np.finfo(dtype).max, np.finfo(dtype).smallest_subnormal, np.finfo(dtype).tiny
    a = np.array([top, -top, 1.5, np.inf, np.nan, top, 3.0, -top, normal, -normal, normal, 1.0], dtype)
    b = np.array([top, -top, 2.5, 1.0, 1.0, -top, -1.0, top, normal, -normal, 3 * normal, normal], dtype)
    low = np.array([least, 3 * least, -least, least], dtype), np.array([least, least, -3 * least, 1.0], dtype)
    wide = a.astype(np.float64) + b.astype(np.float64)
    spread = a.astype(np.float64) - b.astype(np.float64)
    finite = np.isfinite(a) & np.isfinite(b)
    with np.errstate(all="ignore"):
        total = np.where(finite, np.clip(wide, -float(top), float(top)), wide).astype(dtype)
        difference = np.where(finite, np.clip(spread, -float(top), float(top)), spread).astype(dtype)
        mean = (wide / 2).astype(dtype)
    for device in krn.devices():
        with device:
            got = [np.zeros_like(a) for _ in range(3)]
            held(a, b, *got)
            for name, value, want in zip(
                ("avg", "saturating_add", "saturating_sub"), got, (mean, total, difference), strict=True
            ):
                assert np.array_equal(value, want, equal_nan=True), (device.target.arch, name, value, want)
            if device.target.denormal_flushes:
                continue
            got = [np.zeros_like(low[0]) for _ in range(3)]
            held(*low, *got)
            want = ((low[0].astype(np.float64) + low[1].astype(np.float64)) / 2).astype(dtype)
            assert np.array_equal(got[0], want), (device.target.arch, got[0], want)


@kernel
def converted_exactly(x: Vector[T.u16], out: Vector[T.f16]) -> None:
    for i in items(x):
        out[i] = x[i].to(T.f16, exact=True)


@kernel
def float_exactly(x: Vector[T.f32], out: Vector[T.f16]) -> None:
    for i in items(x):
        out[i] = x[i].to(T.f16, exact=True)


def test_an_exact_conversion_of_an_integer_raises_where_the_float_does_not_hold_it_on_every_device() -> None:
    x = np.array([0, 7, 2048, 4096, 65504], np.uint16)
    for device in krn.devices():
        with device:
            out = np.zeros(x.size, np.float16)
            converted_exactly(x, out)
            assert np.array_equal(out, x.astype(np.float16)), (device.target.arch, out)
            with pytest.raises(OverflowError, match="u16 value is not held exactly by f16"):
                converted_exactly(np.array([1, 2049], np.uint16), np.zeros(2, np.float16))
            with pytest.raises(CaptureError, match="`exact=True` is for an integer that becomes a float"):
                float_exactly(np.ones(2, np.float32), np.zeros(2, np.float16))
