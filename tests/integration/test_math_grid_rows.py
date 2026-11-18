"""The functions of `krn.math` whose result depends on the grid of the operand's own type, on every device.

They are the directed sum, difference, product, quotient, reciprocal, root and fused product of `f64` operands, and
`nextafter`, `spacing`, `fma` and `ldexp` of the half precision types. The reference is exact rational arithmetic: the
exact value of the operation as a fraction, placed on the grid of the type by comparing fractions, so no float
rounding stands between a device and the answer. The grid of a half precision type is walked through its bits here as
well, by code that shares nothing with the rows under test. `f64` is refused by name where the target has no 64-bit
float. A directed operation of halves, and a fused product of halves on a target with no instruction for it, is
computed in the type itself: the result of the type stepped by the sign of its exact residual, a table of every code
for the root and the reciprocal, and one rounding on the integers of the bits for the fused product."""

from collections.abc import Callable
from fractions import Fraction

import ml_dtypes
import numpy as np
import pytest

import krn
from krn import Feature, Matrix, Vector, items, kernel, math
from krn import types as T
from krn.errors import TargetError
from tests.helpers.exact_grid import Grid, mismatches, nearest, placed, step, toward

HALVES = (np.float16, ml_dtypes.bfloat16)
DIRECTED = (
    "add_rd", "add_ru", "add_rz", "sub_rd", "sub_ru", "sub_rz", "mul_rd", "mul_ru", "mul_rz", "div_rd", "div_ru",
    "div_rz", "recip_rd", "recip_ru", "recip_rz", "sqrt_rd", "sqrt_ru", "sqrt_rz", "fma_rd", "fma_ru", "fma_rz",
)  # fmt: skip
SIDES = {"rd": "down", "ru": "up", "rz": "zero"}
# the exact value of each kind of function, from the fractions of the terms it forms
EXACT: dict[str, Callable[[Fraction, Fraction, Fraction], Fraction]] = {
    "add": lambda x, y, _: x + y,
    "sub": lambda x, y, _: x + y,
    "mul": lambda x, y, _: x * y,
    "div": lambda x, y, _: x / y,
    "recip": lambda x, y, _: x / y,
    "fma": lambda x, y, z: x * y + z,
}
DECADES = {np.float16: 4.0, ml_dtypes.bfloat16: 12.0, np.float64: 150.0}  # the decades a sample of each grid spans
NO_FLOAT64 = "64-bit float"  # the words of the refusal of an f64 operand on a target without one


@kernel
def directed[F: T.fp](a: Vector[F], b: Vector[F], c: Vector[F], out: Matrix[F]) -> None:
    """Row k of `out` is the function `DIRECTED[k]` of the operands."""
    for i in items(a.shape[0]):
        out[0, i] = math.add(a[i], b[i], T.rd)
        out[1, i] = math.add(a[i], b[i], T.ru)
        out[2, i] = math.add(a[i], b[i], T.rz)
        out[3, i] = math.sub(a[i], b[i], T.rd)
        out[4, i] = math.sub(a[i], b[i], T.ru)
        out[5, i] = math.sub(a[i], b[i], T.rz)
        out[6, i] = math.mul(a[i], b[i], T.rd)
        out[7, i] = math.mul(a[i], b[i], T.ru)
        out[8, i] = math.mul(a[i], b[i], T.rz)
        out[9, i] = math.div(a[i], b[i], T.rd)
        out[10, i] = math.div(a[i], b[i], T.ru)
        out[11, i] = math.div(a[i], b[i], T.rz)
        out[12, i] = math.recip(a[i], T.rd)
        out[13, i] = math.recip(a[i], T.ru)
        out[14, i] = math.recip(a[i], T.rz)
        out[15, i] = math.sqrt(a[i], T.rd)
        out[16, i] = math.sqrt(a[i], T.ru)
        out[17, i] = math.sqrt(a[i], T.rz)
        out[18, i] = math.fma(a[i], b[i], c[i], T.rd)
        out[19, i] = math.fma(a[i], b[i], c[i], T.ru)
        out[20, i] = math.fma(a[i], b[i], c[i], T.rz)


@kernel
def neighbors[H: T.fp](x: Vector[H], y: Vector[H], after: Vector[H], gap: Vector[H]) -> None:
    for i in items(x.shape[0]):
        after[i] = math.nextafter(x[i], y[i])
        gap[i] = math.spacing(x[i])


@kernel
def fused[H: T.fp](a: Vector[H], b: Vector[H], c: Vector[H], out: Vector[H]) -> None:
    for i in items(a.shape[0]):
        out[i] = math.fma(a[i], b[i], c[i])


@kernel
def scaled[H: T.fp](x: Vector[H], n: Vector[T.i32], out: Vector[H]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.ldexp(x[i], n[i])


@kernel
def ten(x: Vector[T.f64], out: Vector[T.f64]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.exp10(x[i])


def root_toward(x: float, grid: Grid, *, up: bool) -> np.floating:
    """The root of a positive finite x on one side of the grid, by comparing squares as fractions."""
    value = placed(float(np.sqrt(x)), grid)
    exact = Fraction(x)
    while Fraction(float(value)) ** 2 > exact:
        value = step(value, up=False)
    while Fraction(float(step(value, up=True))) ** 2 <= exact:
        value = step(value, up=True)
    return value if not up or Fraction(float(value)) ** 2 == exact else step(value, up=True)


def zero_of(terms: tuple[float, float], side: str) -> float:
    """The exact zero sum of two terms, signed as IEEE 754 signs it.

    It is -0 toward minus infinity unless both terms are +0, and +0 on the other sides unless both are -0."""
    plus = all(term == 0 and not np.signbit(term) for term in terms)
    minus = all(term == 0 and np.signbit(term) for term in terms)
    return (0.0 if plus else -0.0) if side == "down" else (-0.0 if minus else 0.0)


def terms_of(kind: str, x: float, y: float, z: float) -> tuple[float, float, float]:
    """The operands as the sum, product or quotient that a kind of function forms.

    A difference adds a negation, a reciprocal divides one, and only a fused product reads the third operand."""
    if kind == "sub":
        return x, -y, 0.0
    if kind == "recip":
        return 1.0, x, 0.0
    return x, y, z if kind == "fma" else 0.0


def ieee(kind: str, x: float, y: float, z: float) -> float:
    """The IEEE result of a kind of function on the terms it forms, in float64."""
    with np.errstate(all="ignore"):
        wide = np.float64(x)
        results = {"add": wide + y, "sub": wide + y, "mul": wide * y, "div": wide / y, "recip": wide / y}
        results |= {"fma": wide * y + z, "sqrt": np.sqrt(wide)}
    return float(results[kind])


def wanted(name: str, first: np.floating, second: np.floating, third: np.floating) -> np.floating:
    """The result the directed function `name` has for one set of operands of one type."""
    kind, side = name.split("_")[0], SIDES[name.split("_")[1]]
    grid = type(first)
    x, y, z = terms_of(kind, float(first), float(second), float(third))
    if kind == "sqrt":
        return root_toward(x, grid, up=side == "up") if np.isfinite(x) and x > 0 else placed(ieee(kind, x, y, z), grid)
    if not np.isfinite([x, y, z]).all() or (kind in ("mul", "div", "recip") and (x == 0 or y == 0)):
        return placed(ieee(kind, x, y, z), grid)
    exact = EXACT[kind](Fraction(x), Fraction(y), Fraction(z))
    if exact == 0:
        return placed(zero_of((x * y, z) if kind == "fma" else (x, y), side), grid)
    return toward(exact, grid, side)


def operands(grid: Grid, count: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Three arrays of dtype `grid` and shape (100 + 2 * count,): the operands of one function.

    The pairings are every pair of the special values, the first sample spans the decades of the grid, and the second
    holds products that cancel against the third operand."""
    rng = np.random.default_rng(2026)
    special = np.array([0.0, -0.0, 1.0, -1.0, 3.0, 0.1, 2.5, np.inf, -np.inf, np.nan], np.float64)
    spread = [rng.standard_normal(count) * 10.0 ** rng.uniform(-DECADES[grid], DECADES[grid], count) for _ in range(3)]
    near = [rng.standard_normal(count) * 10.0 ** rng.uniform(-2, 2, count) for _ in range(2)]
    with np.errstate(all="ignore"):
        first = np.concatenate([np.repeat(special, special.size), spread[0], near[0]]).astype(grid)
        second = np.concatenate([np.tile(special, special.size), spread[1], near[1]]).astype(grid)
        cancelling = -(near[0].astype(grid).astype(np.float64) * near[1].astype(grid).astype(np.float64))
        third = np.concatenate([np.roll(np.repeat(special, special.size), 7), spread[2], cancelling]).astype(grid)
    # the largest value beside one and a half of its spacings: a sum whose error leaves the range in TwoSum
    top = float(ml_dtypes.finfo(grid).max)
    beside = 1.5 * (top - float(step(grid(top), up=False)))
    first[:2], second[:2], third[:2] = [-beside, beside], [top, -top], [0.0, 0.0]
    # twice the largest value less itself: the product leaves the range, and the fused result is in it
    first[2:4], second[2:4], third[2:4] = [top, -top], [2.0, 2.0], [-top, top]
    if grid is np.float64:
        # a product on the midpoint past the largest float beside the smallest c, which alone holds the result in
        # range; then a product that rounds up to half a spacing of the largest float, so that its rounded sum with
        # that float is an infinity where the fused one is not
        first[4:6] = [(2.0**27 - 1) * 2.0**485, 2.0**485 * (1 - 2.0**-30)]
        second[4:6] = [(2.0**27 + 1) * 2.0**485, 2.0**485 * (1 + 2.0**-30)]
        third[4:6] = [-(2.0**-1074), top]
    return first, second, third


def following(here: np.floating, there: np.floating) -> np.floating:
    """The value `nextafter(here, there)` has on the grid of its operands."""
    if np.isnan(here) or np.isnan(there):
        return here + there
    return there if here == there else step(here, up=float(there) > float(here))


def gap_of(here: np.floating) -> np.floating:
    """The value `spacing(here)` has.

    It is the gap to the next float away from zero, with the sign of the operand."""
    grid, size = type(here), abs(here)
    if not np.isfinite(here):
        return grid(np.nan)
    gap = grid(np.inf) if size == ml_dtypes.finfo(grid).max else grid(float(step(size, up=True)) - float(size))
    return -gap if here < 0 else gap


@pytest.mark.parametrize("name", DIRECTED)
def test_a_directed_result_is_the_grid_value_on_its_side_of_the_exact_one(name: str) -> None:
    grid = np.float64
    first, second, third = operands(grid, 150)
    wants = [wanted(name, *row) for row in zip(first, second, third, strict=True)]
    for device in krn.devices():
        out = np.zeros((len(DIRECTED), first.size), grid)
        if Feature.FLOAT64 not in device.target.features:
            with pytest.raises(TargetError, match=NO_FLOAT64):
                directed[device](first, second, third, out)
            continue
        directed[device](first, second, third, out)
        got = out[DIRECTED.index(name)]
        wrong = mismatches(device, got, wants, count=first.size)
        shown = [(first[i], second[i], third[i], got[i], wants[i]) for i in wrong[:3]]
        assert not wrong, (device.target.arch, name, shown)


@pytest.mark.parametrize("grid", HALVES, ids=["f16", "bf16"])
def test_a_directed_operation_of_halves_is_the_grid_value_on_its_side_on_every_device(grid: Grid) -> None:
    first, second, third = operands(grid, 60)
    wants = {name: [wanted(name, *row) for row in zip(first, second, third, strict=True)] for name in DIRECTED}
    for device in krn.devices():
        out = np.zeros((len(DIRECTED), first.size), grid)
        directed[device](first, second, third, out)
        for row, name in enumerate(DIRECTED):
            wrong = mismatches(device, out[row], wants[name], count=first.size)
            shown = [(first[i], second[i], third[i], out[row][i], wants[name][i]) for i in wrong[:3]]
            assert not wrong, (device.target.arch, name, shown)


@pytest.mark.parametrize("grid", HALVES, ids=["f16", "bf16"])
def test_the_next_value_and_the_spacing_of_a_half_are_on_its_own_grid_on_every_device(grid: Grid) -> None:
    rng = np.random.default_rng(3)
    top = float(ml_dtypes.finfo(grid).max)
    special = np.array([0.0, -0.0, 1.0, -1.0, top, -top, np.inf, -np.inf, np.nan, 0.5, 2.0, 1024.0], np.float64)
    sample = [rng.standard_normal(600) * 10.0 ** rng.uniform(-3, 3, 600) for _ in range(2)]
    here = np.concatenate([np.repeat(special, special.size), sample[0]]).astype(grid)
    there = np.concatenate([np.tile(special, special.size), sample[1]]).astype(grid)
    with np.errstate(all="ignore"):
        wants = {"nextafter": [following(*pair) for pair in zip(here, there, strict=True)]}
        wants["spacing"] = [gap_of(value) for value in here]
    for device in krn.devices():
        got = {"nextafter": np.zeros_like(here), "spacing": np.zeros_like(here)}
        neighbors[device](here, there, got["nextafter"], got["spacing"])
        for name, values in wants.items():
            wrong = mismatches(device, got[name], values)
            assert not wrong, (device.target.arch, name, [(here[i], there[i], got[name][i], values[i]) for i in wrong])


@pytest.mark.parametrize("grid", HALVES, ids=["f16", "bf16"])
def test_a_fused_product_of_halves_rounds_the_exact_value_once_or_is_refused_by_name(grid: Grid) -> None:
    first, second, third = operands(grid, 400)
    # each product is a tie of one grid (289 for bf16, 2049 for f16) beside a c below half a float32 spacing of it,
    # so a float32 sum lands on the tie and a second rounding would go to even whatever the sign of c
    first[:4], second[:4], third[:4] = [17, 17, 3, 3], [17, 17, 683, 683], [1e-6, -1e-6, 6e-5, -6e-5]
    # a product past the largest float32 beside a c that brings the sum back, and one that does not
    top = float(ml_dtypes.finfo(grid).max)
    first[4:8], second[4:8], third[4:8] = [top, top, -top, top], [2, 1.5, 2, 4], [-top, -top / 2, top, -top]
    # a finite product, however large, beside an infinite c is that c
    first[8:10], second[8:10], third[8:10] = [top, -top], [top, top], [-np.inf, np.inf]
    wants: list[np.floating] = []
    for row in zip(first, second, third, strict=True):
        x, y, z = (float(value) for value in row)
        if not np.isfinite([x, y, z]).all():
            wants.append(placed(ieee("fma", x, y, z), grid))
            continue
        exact = Fraction(x) * Fraction(y) + Fraction(z)
        # an exact zero is +0 in rounding to nearest unless both terms are -0, as on the upward side
        wants.append(placed(zero_of((x * y, z), "up"), grid) if exact == 0 else nearest(exact, grid))
    for device in krn.devices():
        out = np.zeros_like(first)
        fused[device](first, second, third, out)  # the device's fused instruction, or one rounding on the bits
        wrong = mismatches(device, out, wants)
        assert not wrong, (device.target.arch, [(first[i], second[i], third[i], out[i], wants[i]) for i in wrong])


@pytest.mark.parametrize("grid", HALVES, ids=["f16", "bf16"])
def test_a_half_scaled_by_a_power_of_two_rounds_once_on_every_device(grid: Grid) -> None:
    rng = np.random.default_rng(9)
    values = np.concatenate([[0.0, -0.0, 1.0, -1.5, np.inf, np.nan, 3.0], rng.standard_normal(600) * 8]).astype(grid)
    powers = np.concatenate([[5, 5, -30, 30, 2, 2, -14], rng.integers(-40, 41, 600)]).astype(np.int32)
    two = Fraction(2)
    wants: list[np.floating] = [
        nearest(Fraction(float(value)) * two ** int(power), grid) if np.isfinite(value) and value != 0 else grid(value)
        for value, power in zip(values, powers, strict=True)
    ]
    for device in krn.devices():
        out = np.zeros_like(values)
        scaled[device](values, powers, out)
        wrong = mismatches(device, out, wants)
        assert not wrong, (device.target.arch, [(values[i], powers[i], out[i], wants[i]) for i in wrong])


def test_the_float64_power_of_ten_is_within_two_last_places_where_the_target_has_one() -> None:
    exponents = np.concatenate([np.arange(-20.0, 21.0), np.random.default_rng(1).uniform(-300, 300, 2000)])
    whole = exponents == np.round(exponents)
    want = np.array(
        [float(Fraction(10) ** int(e)) if exact else 10.0**e for e, exact in zip(exponents, whole, strict=True)]
    )
    for device in krn.devices():
        out = np.zeros_like(exponents)
        if Feature.FLOAT64 not in device.target.features:
            with pytest.raises(TargetError, match=NO_FLOAT64):
                ten[device](exponents, out)
            continue
        ten[device](exponents, out)
        worst = int(np.argmax(np.abs(out - want) / np.spacing(want)))
        assert (np.abs(out - want) <= 2 * np.spacing(want)).all(), (device.target.arch, exponents[worst], out[worst])
