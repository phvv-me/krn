"""`math.is_(x, classes)` on every device: the IEEE 754 classes of a float, read from its bits, and the same test of
an integer and of a complex value, with the spellings a mode takes and the calls it refuses.

The reference is independent of krn: the class of a float is decided from its bit pattern in Python (the exponent
field and the fraction field), so a device whose arithmetic reads a subnormal as zero must still report one.
"""

import importlib.util
import itertools
import sys
import warnings
from fractions import Fraction
from pathlib import Path
from types import ModuleType

import ml_dtypes
import numpy as np
import pytest

import krn
from krn import atomic, block, math
from krn import types as T
from krn.errors import CaptureError, TargetError
from tests.helpers.exact_grid import toward

pytestmark = pytest.mark.hardware

# a float type: its NumPy type, the unsigned type of its width, and its fraction bits
FLOATS: dict[str, tuple[type[np.generic], type[np.unsignedinteger], int]] = {
    "f16": (np.float16, np.uint16, 10),
    "bf16": (ml_dtypes.bfloat16, np.uint16, 7),
    "f32": (np.float32, np.uint32, 23),
    "f64": (np.float64, np.uint64, 52),
}
INTEGERS = {"i8": np.int8, "i32": np.int32, "i64": np.int64, "u16": np.uint16, "u64": np.uint64}
SINGLE = list(T.Class)
NAMED = (
    T.nan, T.inf, T.normal, T.subnormal, T.zero, T.finite, T.negative, T.positive, ~T.nan,
    -T.inf, T.inf | -T.inf, -T.zero,
    T.zero | (T.subnormal & T.positive), T.nan | T.inf | T.zero, T.nan & T.inf, ~(T.nan & T.inf),
)  # fmt: skip
TESTS = (*SINGLE, *(a | b for a, b in itertools.combinations(SINGLE, 2)), *NAMED)


def written(classes: T.Class) -> str:
    """The flag as a kernel writes it.

    Its members are joined, and the empty flag is a meet of 2 disjoint classes."""
    return " | ".join(f"T.Class.{member.name}" for member in T.Class if member in classes) or "T.nan & T.inf"


def kernels(label: str, directory: Path) -> ModuleType:
    """A module with one kernel that stores every test of `TESTS` of each element, a row a test."""
    lines = [
        "from krn import Matrix, Vector, items, kernel, math",
        "from krn import types as T",
        "",
        "",
        "@kernel",
        f"def classes(x: Vector[T.{label}], out: Matrix[T.u1]) -> None:",
        "    for i in items(x.shape[0]):",
        *(f"        out[{row}, i] = math.is_(x[i], {written(classes)})" for row, classes in enumerate(TESTS)),
    ]
    return loaded(directory / f"classes_{label}.py", "\n".join(lines) + "\n")


def loaded(path: Path, text: str) -> ModuleType:
    """The module of a kernel file written with `text`."""
    path.write_text(text)
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[path.stem] = module
    spec.loader.exec_module(module)
    return module


def run(module: ModuleType, device: krn.host.Device, values: np.ndarray) -> np.ndarray | None:
    """The stored tests of `values` on a device, or None where the type is refused.

    values: array of shape (n,). The result is a bool array of shape (tests, n)."""
    out = np.zeros((len(TESTS), values.shape[0]), np.bool_)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            module.classes[device](values, out)
        except CaptureError, TargetError:
            return None
    return out


def class_of(word: int, bits: int, fraction: int) -> T.Class:
    """The class of a float from its bit pattern."""
    sign, infinity = 1 << (bits - 1), ((1 << (bits - 1 - fraction)) - 1) << fraction
    magnitude, side = word & (sign - 1), "NEGATIVE" if word & sign else "POSITIVE"
    if magnitude > infinity:
        return T.Class.QUIET_NAN if magnitude & (1 << (fraction - 1)) else T.Class.SIGNALING_NAN
    names = ((0, "ZERO"), ((1 << fraction) - 1, "SUBNORMAL"), (infinity - 1, "NORMAL"), (infinity, "INFINITY"))
    return T.Class[f"{side}_{next(name for last, name in names if magnitude <= last)}"]


def patterns(bits: int, fraction: int) -> np.ndarray:
    """Bit patterns of a float type that hold every class of both signs.

    They are the ends of each class and 200 drawn patterns, as a uint64 array of shape (426,)."""
    sign, infinity = 1 << (bits - 1), ((1 << (bits - 1 - fraction)) - 1) << fraction
    quiet = infinity | 1 << (fraction - 1)
    ends = [0, 1, 2, (1 << fraction) - 1, 1 << fraction, (1 << fraction) + 1, infinity - 1, infinity, infinity + 1]
    ends += [quiet - 1, quiet, quiet + 1, sign - 1]
    drawn = [int(value) for value in np.random.default_rng(7).integers(0, sign, 200, dtype=np.uint64)]
    return np.array([*ends, *drawn, *(value | sign for value in (*ends, *drawn))], np.uint64)


@pytest.mark.parametrize("label", list(FLOATS))
def test_every_class_and_pair_of_classes_of_a_float_is_read_from_its_bits_on_every_device(
    label: str, tmp_path: Path
) -> None:
    floating, word, fraction = FLOATS[label]
    bits = np.dtype(word).itemsize * 8
    words = patterns(bits, fraction).astype(word)
    truth = [class_of(int(value), bits, fraction) for value in words]
    want = np.array([[member in classes for member in truth] for classes in TESTS])
    module = kernels(label, tmp_path)
    lowered = 0
    for device in krn.devices():
        got = run(module, device, words.view(floating))
        if got is None:
            assert label == "f64", (device.target.arch, label)  # only a 64-bit float may be missing from a device
            continue
        lowered += 1
        wrong = np.argwhere(got != want)
        assert not wrong.size, (device.target.arch, label, written(TESTS[wrong[0][0]]), hex(int(words[wrong[0][1]])))
    assert lowered or label == "f64"


@pytest.mark.parametrize("label", list(INTEGERS))
def test_an_integer_is_zero_or_normal_and_never_another_class(label: str, tmp_path: Path) -> None:
    info = np.iinfo(INTEGERS[label])
    values = np.array([info.min, info.max, 0, 1, 7, *([-1, -5] if info.min < 0 else [2, 3])], INTEGERS[label])
    truth = [
        T.Class.NEGATIVE_NORMAL if value < 0 else T.Class.POSITIVE_ZERO if value == 0 else T.Class.POSITIVE_NORMAL
        for value in values.tolist()
    ]
    want = np.array([[member in classes for member in truth] for classes in TESTS])
    module = kernels(label, tmp_path)
    for device in krn.devices():
        got = run(module, device, values)
        assert got is not None and np.array_equal(got, want), (device.target.arch, label)


@krn.kernel
def complex_classes(z: krn.Vector[T.c64], out: krn.Matrix[T.u1]) -> None:
    for i in krn.items(z.shape[0]):
        out[0, i] = math.is_(z[i], T.nan)
        out[1, i] = z[i].is_(T.inf | -T.inf)
        out[2, i] = math.is_(z[i], classes=T.finite)
        out[3, i] = math.is_(z[i], T.zero)
        out[4, i] = math.is_(z[i], T.subnormal)
        out[5, i] = math.is_(z[i], T.normal)


def test_a_complex_value_is_infinite_when_a_part_is_then_a_nan_then_the_class_of_its_larger_part() -> None:
    parts = np.array([0.0, -0.0, 1.0, -2.5, np.inf, -np.inf, np.nan, 1e-40, -1e-42, 3e38], np.float32)
    z = np.array([complex(a, b) for a, b in itertools.product(parts, parts)], np.complex64)
    real, imag = np.abs(z.real), np.abs(z.imag)
    endless = np.isinf(real) | np.isinf(imag)
    missing = (np.isnan(real) | np.isnan(imag)) & ~endless
    number = ~endless & ~missing
    larger = np.where(number, np.fmax(real, imag), 0)
    least = np.finfo(np.float32).tiny
    want = np.array(
        [
            missing,
            endless,
            number,
            number & (larger == 0),
            number & (larger > 0) & (larger < least),
            number & (larger >= least),
        ]
    )
    for device in krn.devices():
        out = np.zeros((6, z.shape[0]), np.bool_)
        complex_classes[device](z, out)
        assert np.array_equal(out, want), (device.target.arch, np.argwhere(out != want)[:3].tolist())


@krn.kernel
def spellings(x: krn.Matrix[T.f32], tiles: krn.Matrix[T.u1], flat: krn.Vector[T.u1], folded: krn.Vector[T.u1]) -> None:
    rows, cols = block.tile(4), slice(0, 4)
    tiles[rows, cols] = x[rows, cols].is_(T.subnormal | T.zero)
    for i in krn.items(4):
        flat[i] = x[0, i].is_(T.finite)
    folded[0] = math.is_(-1, T.negative)
    folded[1] = math.is_(0.0, T.zero & T.positive)
    folded[2] = math.is_(1e-320, T.subnormal)
    folded[3] = math.is_(-1, T.nan | T.zero)


def test_the_method_a_tile_and_a_literal_give_the_same_test_as_the_function() -> None:
    values = [0.0, -0.0, 1.0, np.inf, -np.inf, np.nan, 1e-40, -1e-40, -3.0, 2.0, 1e-39, -1e30, 5.0, -0.5, 7.0, 1e-44]
    x = np.array(values, np.float32).reshape(4, 4)
    for device in krn.devices():
        tiles, flat, folded = np.zeros((4, 4), np.bool_), np.zeros(4, np.bool_), np.zeros(4, np.bool_)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            spellings[device](x, tiles, flat, folded, launch=krn.Blocks(1))
        assert np.array_equal(tiles, np.abs(x) < np.finfo(np.float32).tiny), device.target.arch
        assert np.array_equal(flat, np.isfinite(x[0])), device.target.arch
        assert folded.tolist() == [True, True, True, False], device.target.arch


@krn.kernel
def counted(counter: krn.Vector[T.i32], out: krn.Vector[T.u1]) -> None:
    for i in krn.items(out.shape[0]):
        out[i] = math.is_(atomic.add(counter, 0, 1), T.nan | T.normal)


def test_an_operand_with_an_effect_is_read_once() -> None:
    for device in krn.devices():
        counter, out = np.zeros(1, np.int32), np.zeros(8, np.bool_)
        counted[device](counter, out)
        assert counter[0] == 8, (device.target.arch, counter[0])
        assert out.sum() == 7, (device.target.arch, out)  # every value the counter held but its first, zero


@krn.kernel
def named_operands(a: krn.Vector[T.f32], b: krn.Vector[T.f32], out: krn.Vector[T.f32]) -> None:
    for i in krn.items(a.shape[0]):
        out[i] = math.add(x=a[i], y=b[i], rounding=T.ru)


def test_operands_by_keyword_reach_the_operation_a_mode_selects() -> None:
    a, b = np.array([1.0, 3.5, -2.25], np.float32), np.array([2.0**-24, 1e-9, 3e-8], np.float32)
    want = [toward(Fraction(float(x)) + Fraction(float(y)), np.float32, "up") for x, y in zip(a, b, strict=True)]
    for device in krn.devices():
        out = np.zeros(3, np.float32)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            named_operands[device](a, b, out)
        assert out.tolist() == [float(value) for value in want], device.target.arch


def refused(body: str, directory: Path, name: str) -> str:
    """The message of the capture error that a kernel with the line `body` raises on the first device."""
    text = (
        "from krn import Vector, items, kernel, math\nfrom krn import types as T\nfrom krn.types import nan\n\n\n"
        "@kernel\ndef entry(x: Vector[T.f32], z: Vector[T.c64], out: Vector[T.f32], flag: Vector[T.u1]) -> None:\n"
        f"    for i in items(x.shape[0]):\n        {body}\n"
    )
    module = loaded(directory / f"{name}.py", text)
    device = next(iter(krn.devices()))
    arrays = (np.ones(2, np.float32), np.ones(2, np.complex64), np.zeros(2, np.float32), np.zeros(2, np.bool_))
    with pytest.raises(CaptureError) as raised:
        module.entry[device](*arrays)
    return str(raised.value)


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ("out[i] = math.add(x[i], x[i], x[i])", "reads `rounding` when the kernel is captured"),
        ("out[i] = math.add(x[i], x[i], T.ru, x[i])", "takes 2 operands and `rounding`"),
        ("out[i] = math.add(x[i], x[i], T.ru, rounding=T.rd)", "takes 2 operands and `rounding`"),
        ("out[i] = math.add(x[i], x[i], T.ru, z=x[i])", "unexpected argument `z`"),
        ("out[i] = math.add(x[i], rounding=T.ru)", "needs a value for `y`"),
        ("out[i] = math.sqrt(x[i], T.Rounding('sideways'))", "reads `rounding` when the kernel is captured"),
        ("flag[i] = math.is_(x[i])", "reads `classes` when the kernel is captured"),
        ("flag[i] = math.is_(x[i], T.nan, word=0)", "unexpected argument `word`"),
        ("flag[i] = math.is_(z[i], T.negative)", "a complex value has no sign"),
        ("nan = x[i]\n        flag[i] = math.is_(x[i], nan | T.inf)", "reads `classes` when the kernel is captured"),
    ],
)
def test_a_call_that_misuses_a_mode_is_refused_by_name(body: str, message: str, tmp_path: Path) -> None:
    assert message in refused(body, tmp_path, f"refused_{abs(hash(body))}")
