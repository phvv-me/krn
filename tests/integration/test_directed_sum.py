"""The directed float32 operations (`add_*`, `mul_*`, `div_*`, `sqrt_*` and `recip_*`, each rounded toward minus
infinity, plus infinity, plus zero) on every device `krn.devices()` lists, against an exact rational reference. A zero
result follows IEEE 754. A nonzero result whose value is subnormal is the open range of the composed route: it is not
claimed exact. A float64 operand is refused by name where the target has no float64; the half precision forms
are held by tests/integration/test_half_forms.py."""

from collections.abc import Callable
from fractions import Fraction

import numpy as np
import pytest

import krn
from krn import Items, Kernel, Vector, items, kernel, math
from krn import types as T
from krn.debug import capture
from krn.errors import TargetError
from krn.facts.targets import CPU, NV, all_targets
from krn.runtime.host import Device

f32 = np.float32
MAX = f32(np.finfo(np.float32).max)
SEED = 2026


@kernel
def add_rd_each(a: Vector[T.f32], b: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(a.shape[0]):
        out[i] = math.add(a[i], b[i], T.rd)


@kernel
def add_ru_each(a: Vector[T.f32], b: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(a.shape[0]):
        out[i] = math.add(a[i], b[i], T.ru)


@kernel
def add_rz_each(a: Vector[T.f32], b: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(a.shape[0]):
        out[i] = math.add(a[i], b[i], T.rz)


@kernel
def mul_rd_each(a: Vector[T.f32], b: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(a.shape[0]):
        out[i] = math.mul(a[i], b[i], T.rd)


@kernel
def mul_ru_each(a: Vector[T.f32], b: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(a.shape[0]):
        out[i] = math.mul(a[i], b[i], T.ru)


@kernel
def mul_rz_each(a: Vector[T.f32], b: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(a.shape[0]):
        out[i] = math.mul(a[i], b[i], T.rz)


@kernel
def div_rd_each(a: Vector[T.f32], b: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(a.shape[0]):
        out[i] = math.div(a[i], b[i], T.rd)


@kernel
def div_ru_each(a: Vector[T.f32], b: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(a.shape[0]):
        out[i] = math.div(a[i], b[i], T.ru)


@kernel
def div_rz_each(a: Vector[T.f32], b: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(a.shape[0]):
        out[i] = math.div(a[i], b[i], T.rz)


@kernel
def sqrt_rd_each(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.sqrt(x[i], T.rd)


@kernel
def sqrt_ru_each(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.sqrt(x[i], T.ru)


@kernel
def sqrt_rz_each(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.sqrt(x[i], T.rz)


@kernel
def recip_rd_each(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.recip(x[i], T.rd)


@kernel
def recip_ru_each(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.recip(x[i], T.ru)


@kernel
def recip_rz_each(x: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.recip(x[i], T.rz)


@kernel
def add_rd_double(a: Vector[T.f64], b: Vector[T.f64], out: Vector[T.f64]) -> None:
    for i in items(a.shape[0]):
        out[i] = math.add(a[i], b[i], T.rd)


@kernel
def mul_rd_double(a: Vector[T.f64], b: Vector[T.f64], out: Vector[T.f64]) -> None:
    for i in items(a.shape[0]):
        out[i] = math.mul(a[i], b[i], T.rd)


@kernel
def div_rd_double(a: Vector[T.f64], b: Vector[T.f64], out: Vector[T.f64]) -> None:
    for i in items(a.shape[0]):
        out[i] = math.div(a[i], b[i], T.rd)


@kernel
def sqrt_rd_double(x: Vector[T.f64], out: Vector[T.f64]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.sqrt(x[i], T.rd)


@kernel
def fma_rd_each(a: Vector[T.f32], b: Vector[T.f32], c: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(a.shape[0]):
        out[i] = math.fma(a[i], b[i], c[i], T.rd)


@kernel
def fma_ru_each(a: Vector[T.f32], b: Vector[T.f32], c: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(a.shape[0]):
        out[i] = math.fma(a[i], b[i], c[i], T.ru)


@kernel
def fma_rz_each(a: Vector[T.f32], b: Vector[T.f32], c: Vector[T.f32], out: Vector[T.f32]) -> None:
    for i in items(a.shape[0]):
        out[i] = math.fma(a[i], b[i], c[i], T.rz)


@kernel
def fma_rd_double(a: Vector[T.f64], b: Vector[T.f64], c: Vector[T.f64], out: Vector[T.f64]) -> None:
    for i in items(a.shape[0]):
        out[i] = math.fma(a[i], b[i], c[i], T.rd)


def nearest(x: Fraction) -> np.float32:
    """The float32 nearest an exact rational, ties to even, with subnormals and overflow to infinity."""
    if x == 0:
        return f32(0.0)
    sign = -1.0 if x < 0 else 1.0
    mag = abs(x)
    e = mag.numerator.bit_length() - mag.denominator.bit_length()
    while Fraction(2) ** e > mag:
        e -= 1
    while Fraction(2) ** (e + 1) <= mag:
        e += 1
    unit = max(e - 23, -149)
    scaled = mag / (Fraction(2) ** unit)
    q = scaled.numerator // scaled.denominator
    rest = scaled - q
    if rest > Fraction(1, 2) or (rest == Fraction(1, 2) and q % 2 == 1):
        q += 1
    if q * (2**unit) >= 2**128:
        return f32(sign * np.inf)
    return f32(sign * (q * 2.0**unit))


def rounded(exact: Fraction, mode: str) -> np.float32:
    """The float32 of a nonzero exact value rounded toward the mode: nearest, then one step toward it when nearest lies
    on the far side. Overflow goes to the largest float32 or to infinity, as the mode says."""
    if mode == "rz":
        mode = "rd" if exact > 0 else "ru"
    near = nearest(exact)
    if np.isinf(near):
        if exact > 0:
            return MAX if mode == "rd" else f32(np.inf)
        return f32(-np.inf) if mode == "rd" else -MAX
    if mode == "rd":
        return f32(np.nextafter(near, f32(-np.inf))) if Fraction(float(near)) > exact else near
    return f32(np.nextafter(near, f32(np.inf))) if Fraction(float(near)) < exact else near


def finite(*values: np.float32) -> bool:
    return all(np.isfinite(value) for value in values)


def subnormal(x: np.float32) -> bool:
    return x != 0 and abs(float(x)) < 2.0**-126


def reference(a: np.float32, b: np.float32, mode: str) -> np.float32:
    if not finite(a, b):
        return f32(np.float64(a) + np.float64(b))
    exact = Fraction(float(a)) + Fraction(float(b))
    if exact == 0:
        both_plus = not np.signbit(a) and not np.signbit(b)
        both_minus = bool(np.signbit(a) and np.signbit(b))
        if mode == "rd":
            return f32(0.0) if both_plus else f32(-0.0)
        return f32(-0.0) if both_minus else f32(0.0)
    return rounded(exact, mode)


def product_reference(a: np.float32, b: np.float32, mode: str) -> np.float32:
    if not finite(a, b):
        return f32(np.float64(a) * np.float64(b))
    exact = Fraction(float(a)) * Fraction(float(b))
    if exact == 0:
        return (
            f32(-0.0) if np.signbit(a) != np.signbit(b) else f32(0.0)
        )  # an exact zero product has the XOR of the signs
    return rounded(exact, mode)


def quotient_reference(a: np.float32, b: np.float32, mode: str) -> np.float32:
    if not finite(a, b) or a == 0 or b == 0:
        with np.errstate(all="ignore"):
            return f32(np.float64(a) / np.float64(b))  # an IEEE quotient of a zero, an infinity or a NaN
    return rounded(Fraction(float(a)) / Fraction(float(b)), mode)


def root_reference(x: np.float32, mode: str) -> np.float32:
    if not np.isfinite(x) or x <= 0:
        with np.errstate(all="ignore"):
            return f32(np.sqrt(np.float64(x)))
    near = f32(
        np.sqrt(np.float64(x))
    )  # the float64 root is correctly rounded, and rounding it again to float32 is exact here
    square, exact = Fraction(float(near)) ** 2, Fraction(float(x))
    if mode == "ru":
        return f32(np.nextafter(near, f32(np.inf))) if square < exact else near
    return f32(np.nextafter(near, f32(-np.inf))) if square > exact else near


def reciprocal_reference(x: np.float32, mode: str) -> np.float32:
    return quotient_reference(f32(1.0), x, mode)


def open_range(a: np.float32, b: np.float32) -> bool:
    """A nonzero product below the smallest normal: the open range, whose subnormal result the composed route does not
    handle yet, so no lane there is claimed exact."""
    if not finite(a, b) or a == 0 or b == 0:
        return False
    return abs(Fraction(float(a)) * Fraction(float(b))) < Fraction(2) ** -126


def open_quotient(a: np.float32, b: np.float32) -> bool:
    """A nonzero quotient below the smallest normal: the open range of the composed quotient, not claimed exact."""
    if not finite(a, b) or a == 0 or b == 0:
        return False
    return abs(Fraction(float(a)) / Fraction(float(b))) < Fraction(2) ** -126


def open_reciprocal(x: np.float32) -> bool:
    return open_quotient(f32(1.0), x)


def never(*lanes: np.float32) -> bool:
    return False


def random_bits(rng: np.random.Generator, count: int) -> np.ndarray:
    return rng.integers(0, 2**32, size=count, dtype=np.uint64).astype(np.uint32).view(f32)


def sum_operands(count: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(SEED)
    base = (rng.uniform(1, 2, count) * 2.0 ** rng.integers(-120, 120, count)).astype(f32)
    cancel = (-base + np.spacing(base) * f32(rng.integers(-2, 3, count))).astype(f32)
    sub = rng.integers(1, 2**23, count, dtype=np.uint64).astype(np.uint32).view(f32)
    special = np.array([0.0, -0.0, 1.0, -1.0, MAX, -MAX, 2.0**-149, -(2.0**-149)], f32)
    a = np.concatenate([random_bits(rng, count), base, base, sub, np.repeat(special, special.size)])
    b = np.concatenate([random_bits(rng, count), cancel, base, -sub, np.tile(special, special.size)])
    return a, b


def product_operands(count: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(SEED)
    wide_a = (rng.uniform(1, 2, count) * 2.0 ** rng.integers(-60, 61, count)).astype(f32)
    wide_b = (rng.uniform(1, 2, count) * 2.0 ** rng.integers(-60, 61, count)).astype(f32)
    short_a = (rng.integers(2**12, 2**13, count) * 2.0 ** rng.integers(-60, 61, count)).astype(f32)
    short_b = (rng.integers(2**12, 2**13, count) * 2.0 ** rng.integers(-60, 61, count)).astype(f32)
    big_a = (rng.uniform(1, 2, count) * 2.0 ** rng.integers(91, 121, count)).astype(f32)  # the operand above 2**90
    tiny_a = (rng.uniform(1, 2, count) * 2.0 ** rng.integers(-126, -99, count)).astype(f32)  # the operand below 2**-100
    special = np.array([0.0, -0.0, 1.0, -1.0, MAX, -MAX, 2.0**-126, -(2.0**-126), 2.0**-149, 2.0], f32)
    a = np.concatenate([random_bits(rng, count), wide_a, short_a, big_a, tiny_a, np.repeat(special, special.size)])
    b = np.concatenate([random_bits(rng, count), wide_b, short_b, wide_b, wide_b, np.tile(special, special.size)])
    return a, b


def quotient_operands(count: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(SEED)
    exponent_a = rng.integers(-126, 127, count)
    exponent_b = np.clip(exponent_a - rng.integers(-60, 61, count), -126, 126)  # the quotient stays near 2**-60..2**60
    a_gen = (rng.uniform(1, 2, count) * 2.0**exponent_a).astype(f32)
    b_gen = (rng.uniform(1, 2, count) * 2.0**exponent_b).astype(f32)
    special = np.array([0.0, -0.0, 1.0, -1.0, MAX, -MAX, 2.0**-126, 2.0**-149, 3.0, np.inf, np.nan], f32)
    a = np.concatenate([random_bits(rng, count), a_gen, np.repeat(special, special.size)])
    b = np.concatenate([random_bits(rng, count), b_gen, np.tile(special, special.size)])
    return a, b


def root_operands(count: int) -> np.ndarray:
    rng = np.random.default_rng(SEED)
    wide = (rng.uniform(1, 2, count) * 2.0 ** rng.integers(-126, 127, count)).astype(f32)
    tiny = (rng.uniform(1, 2, count) * 2.0 ** rng.integers(-149, -126, count)).astype(f32)  # subnormal operands
    special = np.array([0.0, -0.0, 1.0, 2.0, 0.5, MAX, 2.0**-149, 2.0**-126, -1.0, np.inf, np.nan], f32)
    return np.concatenate([random_bits(rng, count), wide, tiny, special])


def check(
    device: Device,
    kernel_fn: Kernel,
    mode: str,
    inputs: tuple[np.ndarray, ...],
    expected: Callable[..., np.float32],
    open_lane: Callable[..., bool],
) -> None:
    """Run the kernel on the device and compare each lane with the reference, except the open-range lanes (`open_lane`
    is true for them). A subnormal operand or result on a device that flushes subnormals is that device's declared
    flush,
    so it is not compared."""
    out = np.zeros_like(inputs[0])
    kernel_fn[device](*inputs, out, launch=Items(out.size))
    flushes = bool(device.target.denormal_flushes)
    for index in range(out.size):
        lanes = tuple(values[index] for values in inputs)
        if open_lane(*lanes):
            continue
        want = expected(*lanes, mode)
        if flushes and any(subnormal(value) for value in (*lanes, want)):
            continue
        got = out[index]
        ok = (got == want or (np.isnan(got) and np.isnan(want))) and (np.signbit(got) == np.signbit(want) or want != 0)
        assert ok, (device.target.arch, mode, *(float(value) for value in lanes), float(got), float(want))


def test_the_directed_sums_match_the_exact_rational_reference_on_every_device() -> None:
    a, b = sum_operands(1500)
    for device in krn.devices():
        for kernel_fn, mode in ((add_rd_each, "rd"), (add_ru_each, "ru"), (add_rz_each, "rz")):
            check(device, kernel_fn, mode, (a, b), reference, never)


def test_the_directed_products_match_the_exact_rational_reference_on_every_device() -> None:
    a, b = product_operands(1500)
    for device in krn.devices():
        for kernel_fn, mode in ((mul_rd_each, "rd"), (mul_ru_each, "ru"), (mul_rz_each, "rz")):
            check(device, kernel_fn, mode, (a, b), product_reference, open_range)


def test_the_directed_quotients_match_the_exact_rational_reference_on_every_device() -> None:
    a, b = quotient_operands(1500)
    for device in krn.devices():
        for kernel_fn, mode in ((div_rd_each, "rd"), (div_ru_each, "ru"), (div_rz_each, "rz")):
            check(device, kernel_fn, mode, (a, b), quotient_reference, open_quotient)


def test_the_directed_roots_match_the_exact_rational_reference_on_every_device() -> None:
    x = root_operands(1500)
    for device in krn.devices():
        for kernel_fn, mode in ((sqrt_rd_each, "rd"), (sqrt_ru_each, "ru"), (sqrt_rz_each, "rz")):
            check(device, kernel_fn, mode, (x,), root_reference, never)


def test_the_directed_reciprocals_match_the_exact_rational_reference_on_every_device() -> None:
    x = root_operands(1500)
    for device in krn.devices():
        for kernel_fn, mode in ((recip_rd_each, "rd"), (recip_ru_each, "ru"), (recip_rz_each, "rz")):
            check(device, kernel_fn, mode, (x,), reciprocal_reference, open_reciprocal)


def fma_reference(a: np.float32, b: np.float32, c: np.float32, mode: str) -> np.float32:
    if not finite(a, b, c):
        with np.errstate(all="ignore"):
            return f32(np.float64(a) * np.float64(b) + np.float64(c))
    exact = Fraction(float(a)) * Fraction(float(b)) + Fraction(float(c))
    if exact == 0:
        product_negative = bool(np.signbit(a) != np.signbit(b))
        c_negative = bool(np.signbit(c))
        if mode == "rd":
            return f32(0.0) if not product_negative and not c_negative else f32(-0.0)
        return f32(-0.0) if product_negative and c_negative else f32(0.0)
    return rounded(exact, mode)


def open_fma(a: np.float32, b: np.float32, c: np.float32) -> bool:
    """Lanes outside the normal range of the composed fused product: non-finite operands, a nonzero factor below 2**-100
    (its split parts would be subnormal), a nonzero product below 2**-100, an operand above 2**110 (its split would
    overflow), and a nonzero or overflowing result outside 2**-100..MAX: below 2**-100 the rounding residuals of the sum
    go subnormal on a flushing target. These are not claimed exact yet."""
    if not finite(a, b, c):
        return True
    if any(value != 0 and abs(float(value)) < 2.0**-100 for value in (a, b)):
        return True
    product = Fraction(float(a)) * Fraction(float(b))
    exact = product + Fraction(float(c))
    if product != 0 and abs(product) < Fraction(2) ** -100:
        return True
    if max(abs(float(a)), abs(float(b))) > 2.0**110:
        return True
    return exact != 0 and (abs(exact) < Fraction(2) ** -100 or abs(exact) > Fraction(float(MAX)))


def fma_operands(count: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(SEED)
    a_gen = (rng.uniform(1, 2, count) * 2.0 ** rng.integers(-50, 51, count)).astype(f32)
    b_gen = (rng.uniform(1, 2, count) * 2.0 ** rng.integers(-50, 51, count)).astype(f32)
    c_gen = (rng.uniform(1, 2, count) * 2.0 ** rng.integers(-100, 101, count)).astype(f32)
    product = a_gen.astype(np.float64) * b_gen.astype(np.float64)
    cancel = (-product).astype(f32) + np.spacing((-product).astype(f32)) * f32(rng.integers(-2, 3, count))
    special = np.array([0.0, -0.0, 1.0, -1.0, 2.0, 0.5, MAX, 2.0**-126, 2.0**-149, 3.0], f32)
    n = special.size
    a = np.concatenate([random_bits(rng, count), a_gen, a_gen, np.repeat(special, n)])
    b = np.concatenate([random_bits(rng, count), b_gen, b_gen, np.tile(special, n)])
    c = np.concatenate([random_bits(rng, count), c_gen, cancel.astype(f32), np.tile(special, n)])
    return a, b, c


def test_the_directed_fused_products_match_the_exact_rational_reference_on_every_device() -> None:
    a, b, c = fma_operands(1000)
    for device in krn.devices():
        for kernel_fn, mode in ((fma_rd_each, "rd"), (fma_ru_each, "ru"), (fma_rz_each, "rz")):
            check(device, kernel_fn, mode, (a, b, c), fma_reference, open_fma)


@pytest.mark.parametrize(
    ("kernel_fn", "operands", "name"),
    [
        (add_rd_double, 2, "add_rd"),
        (mul_rd_double, 2, "mul_rd"),
        (div_rd_double, 2, "div_rd"),
        (sqrt_rd_double, 1, "sqrt_rd"),
        (fma_rd_double, 3, "fma_rd"),
    ],
)
def test_a_float64_directed_operation_lowers_on_nvidia_and_the_cpu_and_is_refused_by_name_elsewhere(
    kernel_fn: Callable[..., None], operands: int, name: str
) -> None:
    """The float64 rows are written in `fma`, `frexp`, `ldexp` and `nextafter`, which NVIDIA and the CPU lower.

    Apple has no 64-bit float, and a target with no backend yet lacks those functions, so each refuses by name."""
    arguments = [np.zeros(4, np.float64)] * (operands + 1)
    for target in all_targets():
        if isinstance(target, NV | CPU):
            capture(kernel_fn, *arguments, target=target)
            continue
        with pytest.raises(TargetError) as refused:
            capture(kernel_fn, *arguments, target=target)
        assert "Instead:" in str(refused.value), (name, target.arch, str(refused.value))
