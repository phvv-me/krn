"""The functions of `krn.math` that are closed over the integers, on integer operands of every width, on every device
`krn.devices()` lists, each against NumPy.

A rounding leaves an integer as it is, an extremum picks an operand, a test of a float's special values has one answer,
and `fmod` is C's truncated remainder, all in the operand's own type: no value is converted to a float on the way. A
function whose result leaves the integers is refused by name."""

import numpy as np
import pytest

import krn
from krn import Matrix, Vector, items, kernel, math
from krn import types as T
from krn.errors import CaptureError

DTYPES = (np.int8, np.int16, np.int32, np.int64, np.uint8, np.uint16, np.uint32, np.uint64)


@kernel
def one_operand[I: T.Integer](x: Vector[I], out: Vector[I], op: int) -> None:
    for i in items(x.shape[0]):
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
    for i in items(x.shape[0]):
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
    for i in items(x.shape[0]):
        nan[i] = math.isnan(x[i])
        infinite[i] = math.isinf(x[i])
        finite[i] = math.isfinite(x[i])
        negative[i] = math.signbit(x[i])


@kernel
def flags(x: Vector[T.u1], y: Vector[T.u1], out: Vector[T.u1], finite: Vector[T.u1]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.fmax(math.floor(x[i]), math.sign(y[i]))
        finite[i] = math.isfinite(x[i])


@kernel
def held[F: T.fp](a: Vector[F], b: Vector[F], mean: Vector[F], total: Vector[F], difference: Vector[F]) -> None:
    for i in items(a.shape[0]):
        mean[i] = math.avg(a[i], b[i])
        total[i] = math.saturating_add(a[i], b[i])
        difference[i] = math.saturating_sub(a[i], b[i])


@kernel
def whole_arithmetic[I: T.Integer](x: Vector[I], y: Vector[I], out: Matrix[I]) -> None:
    for i in items(x.shape[0]):
        out[0, i] = math.fdim(x[i], y[i])
        out[1, i] = math.copysign(x[i], y[i])
        out[2, i] = math.fma(x[i], y[i], x[i])


@kernel
def root_of_an_integer(x: Vector[T.i32], out: Vector[T.i32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.sqrt(x[i])


def operands(dtype: type[np.integer]) -> tuple[np.ndarray, np.ndarray]:
    """The ends of the type, zero and a seeded sample, with divisors of both signs that are never zero."""
    info = np.iinfo(dtype)
    rng = np.random.default_rng(2026)
    # each part is built in the type itself: a list that holds 2**64 - 1 beside int64 values would pass through float64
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
        for op, want in enumerate(one):
            out = np.zeros_like(x)
            one_operand[device](x, out, op)
            assert np.array_equal(out, want), (device.target.arch, dtype.__name__, "one operand", op)
        for op, want in enumerate(two):
            out = np.zeros_like(x)
            two_operands[device](x, y, out, op)
            wrong = np.flatnonzero(out != want)[:3]
            assert wrong.size == 0, (device.target.arch, dtype.__name__, op, x[wrong], y[wrong], out[wrong])
        answers = [np.zeros(x.size, np.bool_) for _ in range(4)]
        examined[device](x, *answers)
        assert not answers[0].any() and not answers[1].any() and answers[2].all(), (device.target.arch, dtype.__name__)
        assert np.array_equal(answers[3], x < 0), (device.target.arch, dtype.__name__)


def test_a_one_bit_integer_takes_the_same_rows_on_every_device() -> None:
    x = np.array([False, True, False, True])
    y = np.array([False, False, True, True])
    for device in krn.devices():
        out, finite = np.zeros(4, np.bool_), np.zeros(4, np.bool_)
        flags[device](x, y, out, finite)
        assert np.array_equal(out, x | y) and finite.all(), (device.target.arch, out, finite)


def test_a_function_that_leaves_the_integers_is_refused_by_name_on_every_device() -> None:
    x = np.arange(4, dtype=np.int32)
    for device in krn.devices():
        with pytest.raises(CaptureError, match=r"sqrt takes x: F bound to fp.*convert it with \.to"):
            root_of_an_integer[device](x, np.zeros_like(x))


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
        out = np.zeros((3, x.size), dtype)
        whole_arithmetic[device](x, y, out)
        for name, got, want in zip(("fdim", "copysign", "fma"), out, wants, strict=True):
            wrong = np.flatnonzero(got != want)[:3]
            assert wrong.size == 0, (device.target.arch, name, x[wrong], y[wrong], got[wrong], want[wrong])


@pytest.mark.parametrize("dtype", [np.float16, np.float32], ids=["f16", "f32"])
def test_the_average_and_the_held_sum_of_floats_stay_inside_the_type_on_every_device(dtype: type[np.floating]) -> None:
    top, least, normal = np.finfo(dtype).max, np.finfo(dtype).smallest_subnormal, np.finfo(dtype).tiny
    # the average of 2 equal values is that value down to the smallest normal float, whose halves are below the type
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
        got = [np.zeros_like(a) for _ in range(3)]
        held[device](a, b, *got)
        for name, value, want in zip(
            ("avg", "saturating_add", "saturating_sub"), got, (mean, total, difference), strict=True
        ):
            assert np.array_equal(value, want, equal_nan=True), (device.target.arch, name, value, want)
        if device.target.denormal_flushes:  # a target that flushes subnormals is not asked for one
            continue
        got = [np.zeros_like(low[0]) for _ in range(3)]
        held[device](*low, *got)
        want = ((low[0].astype(np.float64) + low[1].astype(np.float64)) / 2).astype(dtype)
        assert np.array_equal(got[0], want), (device.target.arch, got[0], want)
