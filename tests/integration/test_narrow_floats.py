"""A float of 8 bits or fewer computes in its own type on every device.

`f8e4m3fn`, `f8e5m2`, `f6e2m3`, `f6e3m2` and `f4e2m1` take `+ - * /`, the comparisons and the basic functions of
`krn.math`, each read from a table of every code that capture builds. Every operand is tried: all pairs of codes for
an operator, all codes for a function of one value, and all pairs of the 6-bit and 4-bit types, with a seeded sample
of the 8-bit ones, for a function of 2. Two references judge a result. The first is the device itself by another
route: the operands converted to `f32`, the operation there, and the result converted back, which is the rounding of
the exact value wherever float32 holds it exactly or to more than twice the digits of the type, so the 2 routes agree
bit for bit. The second is mpmath at 200 bits, placed on the grid of the type by comparing exact values, with the
grid read from ml_dtypes: a tie goes to the even code and a value past the range to the largest finite one. NumPy
gives the special values and the sign of a zero. A tile computes each element as a scalar does, and so does an
element loaded from a vector packed 2 codes to a byte (`f4e2m1x2`). A function with no table, and a fused product,
are refused by name with the conversion to write."""

import math as host
from collections.abc import Callable

import ml_dtypes
import mpmath
import numpy as np
import pytest

import krn
from krn import Matrix, Vector, block, items, kernel, math
from krn import types as T
from krn.errors import TargetError

GRIDS = {
    "f8e4m3fn": ml_dtypes.float8_e4m3fn,
    "f8e5m2": ml_dtypes.float8_e5m2,
    "f6e2m3": ml_dtypes.float6_e2m3fn,
    "f6e3m2": ml_dtypes.float6_e3m2fn,
    "f4e2m1": ml_dtypes.float4_e2m1fn,
}
BITS = {"f8e4m3fn": 8, "f8e5m2": 8, "f6e2m3": 6, "f6e3m2": 6, "f4e2m1": 4}
OPERATORS = ("add", "sub", "mul", "div")
ORDERS = ("lt", "le", "gt", "ge", "eq", "ne")
UNARY = (
    "sqrt", "cbrt", "square", "recip", "rsqrt", "exp", "exp2", "expm1", "log", "log2", "log10", "log1p", "sin",
    "cos", "tan", "asin", "acos", "atan", "sinh", "cosh", "tanh", "asinh", "acosh", "atanh", "erf", "erfc", "expit",
    "floor", "ceil", "trunc", "rint", "abs", "sign",
)  # fmt: skip
BINARY = ("pow", "atan2", "hypot", "copysign", "fmax", "fmin", "fmod")
EXACT: dict[str, Callable[..., mpmath.mpf]] = {
    "add": lambda x, y: x + y,
    "sub": lambda x, y: x - y,
    "mul": lambda x, y: x * y,
    "div": lambda x, y: x / y,
    "sqrt": mpmath.sqrt,
    "cbrt": lambda x: mpmath.sign(x) * mpmath.cbrt(abs(x)),
    "square": lambda x: x * x,
    "recip": lambda x: 1 / x,
    "rsqrt": lambda x: 1 / mpmath.sqrt(x),
    "exp": mpmath.exp,
    "exp2": lambda x: mpmath.power(2, x),
    "expm1": mpmath.expm1,
    "log": mpmath.log,
    "log2": lambda x: mpmath.log(x, 2),
    "log10": mpmath.log10,
    "log1p": mpmath.log1p,
    "sin": mpmath.sin,
    "cos": mpmath.cos,
    "tan": mpmath.tan,
    "asin": mpmath.asin,
    "acos": mpmath.acos,
    "atan": mpmath.atan,
    "sinh": mpmath.sinh,
    "cosh": mpmath.cosh,
    "tanh": mpmath.tanh,
    "asinh": mpmath.asinh,
    "acosh": mpmath.acosh,
    "atanh": mpmath.atanh,
    "erf": mpmath.erf,
    "erfc": mpmath.erfc,
    "expit": lambda x: 1 / (1 + mpmath.exp(-x)),
    "floor": mpmath.floor,
    "ceil": mpmath.ceil,
    "trunc": lambda x: mpmath.floor(x) if x >= 0 else mpmath.ceil(x),
    "rint": lambda x: mpmath.nint(x),
    "abs": abs,
    "sign": mpmath.sign,
    "pow": mpmath.power,
    "atan2": mpmath.atan2,
    "hypot": mpmath.hypot,
    "copysign": lambda x, y: abs(x) if y >= 0 else -abs(x),
    "fmax": max,
    "fmin": min,
    "fmod": lambda x, y: mpmath.sign(x) * mpmath.fmod(abs(x), abs(y)),
}
# NumPy's function of each name: the special values and the sign of a zero result, which mpmath does not keep
IEEE: dict[str, Callable[..., np.float64]] = {
    "add": np.add, "sub": np.subtract, "mul": np.multiply, "div": np.divide, "sqrt": np.sqrt, "cbrt": np.cbrt,
    "square": np.square, "recip": np.reciprocal, "rsqrt": lambda x: 1.0 / np.sqrt(x), "exp": np.exp, "exp2": np.exp2,
    "expm1": np.expm1, "log": np.log, "log2": np.log2, "log10": np.log10, "log1p": np.log1p, "sin": np.sin,
    "cos": np.cos, "tan": np.tan, "asin": np.arcsin, "acos": np.arccos, "atan": np.arctan, "sinh": np.sinh,
    "cosh": np.cosh, "tanh": np.tanh, "asinh": np.arcsinh, "acosh": np.arccosh, "atanh": np.arctanh,
    "erf": lambda x: np.float64(host.erf(x)), "erfc": lambda x: np.float64(host.erfc(x)),
    "expit": lambda x: 1.0 / (1.0 + np.exp(-x)), "floor": np.floor, "ceil": np.ceil, "trunc": np.trunc,
    "rint": np.rint, "abs": np.abs, "sign": np.sign, "pow": np.power, "atan2": np.arctan2, "hypot": np.hypot,
    "copysign": np.copysign, "fmax": np.fmax, "fmin": np.fmin, "fmod": np.fmod,
}  # fmt: skip
COMPARE = {
    "lt": np.less,
    "le": np.less_equal,
    "gt": np.greater,
    "ge": np.greater_equal,
    "eq": np.equal,
    "ne": np.not_equal,
}


@kernel
def operators[F: T.fp](a: Vector[F], b: Vector[F], out: Matrix[F], by_float32: Matrix[F], order: Matrix[T.u1]) -> None:
    """Row k of `out` is `OPERATORS[k]` of the operands in their own type, row k of `by_float32` the same operation in
    float32 between 2 conversions, and row k of `order` the comparison `ORDERS[k]`."""
    for i in items(a.shape[0]):
        out[0, i] = a[i] + b[i]
        out[1, i] = a[i] - b[i]
        out[2, i] = a[i] * b[i]
        out[3, i] = a[i] / b[i]
        wide_a, wide_b = a[i].to(T.f32), b[i].to(T.f32)
        by_float32[0, i] = (wide_a + wide_b).to(a.dtype)
        by_float32[1, i] = (wide_a - wide_b).to(a.dtype)
        by_float32[2, i] = (wide_a * wide_b).to(a.dtype)
        by_float32[3, i] = (wide_a / wide_b).to(a.dtype)
        order[0, i] = a[i] < b[i]
        order[1, i] = a[i] <= b[i]
        order[2, i] = a[i] > b[i]
        order[3, i] = a[i] >= b[i]
        order[4, i] = a[i] == b[i]
        order[5, i] = a[i] != b[i]


@kernel
def functions[F: T.fp](x: Vector[F], out: Matrix[F], negated: Vector[F]) -> None:
    """Row k of `out` is the function `UNARY[k]` of each operand."""
    for i in items(x.shape[0]):
        out[0, i] = math.sqrt(x[i])
        out[1, i] = math.cbrt(x[i])
        out[2, i] = math.square(x[i])
        out[3, i] = math.recip(x[i])
        out[4, i] = math.rsqrt(x[i])
        out[5, i] = math.exp(x[i])
        out[6, i] = math.exp2(x[i])
        out[7, i] = math.expm1(x[i])
        out[8, i] = math.log(x[i])
        out[9, i] = math.log2(x[i])
        out[10, i] = math.log10(x[i])
        out[11, i] = math.log1p(x[i])
        out[12, i] = math.sin(x[i])
        out[13, i] = math.cos(x[i])
        out[14, i] = math.tan(x[i])
        out[15, i] = math.asin(x[i])
        out[16, i] = math.acos(x[i])
        out[17, i] = math.atan(x[i])
        out[18, i] = math.sinh(x[i])
        out[19, i] = math.cosh(x[i])
        out[20, i] = math.tanh(x[i])
        out[21, i] = math.asinh(x[i])
        out[22, i] = math.acosh(x[i])
        out[23, i] = math.atanh(x[i])
        out[24, i] = math.erf(x[i])
        out[25, i] = math.erfc(x[i])
        out[26, i] = math.expit(x[i])
        out[27, i] = math.floor(x[i])
        out[28, i] = math.ceil(x[i])
        out[29, i] = math.trunc(x[i])
        out[30, i] = math.rint(x[i])
        out[31, i] = math.abs(x[i])
        out[32, i] = math.sign(x[i])
        negated[i] = -x[i]


@kernel
def pairs[F: T.fp](a: Vector[F], b: Vector[F], out: Matrix[F]) -> None:
    """Row k of `out` is the function `BINARY[k]` of the operands."""
    for i in items(a.shape[0]):
        out[0, i] = math.pow(a[i], b[i])
        out[1, i] = math.atan2(a[i], b[i])
        out[2, i] = math.hypot(a[i], b[i])
        out[3, i] = math.copysign(a[i], b[i])
        out[4, i] = math.fmax(a[i], b[i])
        out[5, i] = math.fmin(a[i], b[i])
        out[6, i] = math.fmod(a[i], b[i])


@kernel
def tiled[F: T.fp](a: Matrix[F], b: Matrix[F], total: Matrix[F], root: Matrix[F], less: Matrix[T.u1]) -> None:
    """The sum, the root and the order of 2 tiles of narrow floats, each element by its table."""
    rows, cols = block.tile(4), slice(0, 64)
    total[rows, cols] = a[rows, cols] + b[rows, cols]
    root[rows, cols] = math.sqrt(a[rows, cols])
    less[rows, cols] = a[rows, cols] < b[rows, cols]


@kernel
def unpacked(a: Vector[T.f4e2m1x2], b: Vector[T.f4e2m1x2], total: Vector[T.f4e2m1], root: Vector[T.f4e2m1]) -> None:
    """The sum and the root of the elements of vectors packed 2 codes to a byte, which load as `f4e2m1`."""
    for i in items(a.shape[0]):
        first, second = a[i].to(T.f4e2m1), b[i].to(T.f4e2m1)  # the type of a loaded element, said for the checkers
        total[i] = first + second
        root[i] = math.sqrt(first)


@kernel
def unlisted(x: Vector[T.f8e4m3fn], out: Vector[T.f8e4m3fn]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.sinpi(x[i])


@kernel
def fused(x: Vector[T.f8e4m3fn], out: Vector[T.f8e4m3fn]) -> None:
    for i in items(x.shape[0]):
        out[i] = math.fma(x[i], x[i], x[i])


class Grid:
    """The values of a narrow float type by code, read from ml_dtypes, and the code a real number rounds to."""

    def __init__(self, label: str) -> None:
        self.label, self.dtype, self.bits = label, GRIDS[label], BITS[label]
        self.values = np.arange(1 << self.bits, dtype=np.uint8).view(self.dtype).astype(np.float64)
        sizes = self.values[: 1 << (self.bits - 1)]
        self.largest = int(np.flatnonzero(np.isfinite(sizes)).max())
        self.nan = int(np.flatnonzero(np.isnan(sizes)).max()) if np.isnan(sizes).any() else self.largest
        self.sizes = [mpmath.mpf(float(size)) for size in sizes[: self.largest + 1]]
        self.sign = 1 << (self.bits - 1)

    def codes(self) -> np.ndarray:
        """Every code of the type, as an array of its dtype and shape (2**bits,)."""
        return np.arange(1 << self.bits, dtype=np.uint8).view(self.dtype)

    def placed(self, exact: mpmath.mpf, negative: bool) -> int:
        """The code of the value nearest the real number `exact`, a tie to the even code, the largest finite value past
        the range, with the sign bit where `negative`."""
        size = abs(exact)
        below = max(code for code, held in enumerate(self.sizes) if held <= size)
        above = min(below + 1, self.largest)
        low, high = size - self.sizes[below], self.sizes[above] - size
        nearer = below if low < high or (low == high and below % 2 == 0) or below == self.largest else above
        return nearer | (self.sign if negative else 0)

    def wanted(self, name: str, *operands: float) -> int:
        """The code of the function or the operator `name` of float64 operands that the type holds."""
        with np.errstate(all="ignore"):
            ieee = float(IEEE[name](*[np.float64(operand) for operand in operands]))
        if ieee != ieee:
            return self.nan
        if not np.isfinite(ieee) or ieee == 0 or not np.isfinite(operands).all() or 0.0 in operands:
            # a special value, a zero whose sign IEEE 754 gives, and a function of a signed zero, which mpmath does
            # not hold: NumPy's value, with an infinity held at the largest finite value
            return self.placed(mpmath.mpf(min(abs(ieee), float(self.sizes[-1]))), bool(np.signbit(ieee)))
        exact = EXACT[name](*[mpmath.mpf(operand) for operand in operands])
        return self.placed(mpmath.re(exact), bool(np.signbit(ieee)))


def all_pairs(grid: Grid) -> tuple[np.ndarray, np.ndarray]:
    """Every pair of codes of the type: 2 arrays of its dtype and shape (4**bits,)."""
    codes = grid.codes()
    return np.repeat(codes, codes.size), np.tile(codes, codes.size)


def differing(got: np.ndarray, wants: list[int] | np.ndarray) -> list[int]:
    """The indices where the codes of `got` differ from `wants`."""
    return np.flatnonzero(got.view(np.uint8) != np.asarray(wants, np.uint8)).tolist()


@pytest.mark.parametrize("label", list(GRIDS))
def test_an_operator_of_narrow_floats_is_the_exact_result_rounded_to_the_type_for_every_pair(label: str) -> None:
    grid = Grid(label)
    a, b = all_pairs(grid)
    wide_a, wide_b = a.astype(np.float64), b.astype(np.float64)
    mpmath.mp.prec = 200
    sample = np.random.default_rng(11).choice(a.size, min(a.size, 4096), replace=False)
    wants = {name: [grid.wanted(name, wide_a[i], wide_b[i]) for i in sample] for name in OPERATORS}
    for device in krn.devices():
        out, by_float32 = np.zeros((4, a.size), grid.dtype), np.zeros((4, a.size), grid.dtype)
        order = np.zeros((6, a.size), np.bool_)
        operators[device](a, b, out, by_float32, order)
        for row, name in enumerate(OPERATORS):
            other = differing(out[row], by_float32[row].view(np.uint8))
            shown = [(wide_a[i], wide_b[i], float(out[row][i]), float(by_float32[row][i])) for i in other[:3]]
            assert not other, (device.target.arch, label, name, "against the float32 route", len(other), shown)
            wrong = differing(out[row][sample], wants[name])
            shown = [(wide_a[sample[i]], wide_b[sample[i]], int(out[row].view(np.uint8)[sample[i]])) for i in wrong[:3]]
            assert not wrong, (device.target.arch, label, name, "against mpmath", len(wrong), shown)
        for row, name in enumerate(ORDERS):
            with np.errstate(all="ignore"):
                assert np.array_equal(order[row], COMPARE[name](wide_a, wide_b)), (device.target.arch, label, name)


@pytest.mark.parametrize("label", list(GRIDS))
def test_a_function_of_a_narrow_float_is_its_exact_value_rounded_to_the_type_for_every_code(label: str) -> None:
    grid = Grid(label)
    x = grid.codes()
    wide = x.astype(np.float64)
    mpmath.mp.prec = 200
    wants = {name: [grid.wanted(name, value) for value in wide] for name in UNARY}
    for device in krn.devices():
        out, negated = np.zeros((len(UNARY), x.size), grid.dtype), np.zeros(x.size, grid.dtype)
        functions[device](x, out, negated)
        for row, name in enumerate(UNARY):
            # the sign functions act on the sign bit of the code alone, so an infinity and a NaN keep their bits
            cleared = [code & ~grid.sign for code in range(x.size)]
            wrong = differing(out[row], cleared if name == "abs" else wants[name])
            shown = [(wide[i], float(out[row][i]), wants[name][i]) for i in wrong[:4]]
            assert not wrong, (device.target.arch, label, name, len(wrong), shown)
        flipped = [code ^ grid.sign for code in range(x.size)]
        assert not differing(negated, flipped), (device.target.arch, label, "negation")


@pytest.mark.parametrize("label", list(GRIDS))
def test_a_function_of_2_narrow_floats_is_its_exact_value_rounded_to_the_type(label: str) -> None:
    grid = Grid(label)
    a, b = all_pairs(grid)
    chosen = np.random.default_rng(13).choice(a.size, min(a.size, 4096), replace=False)
    a, b = a[chosen], b[chosen]
    wide_a, wide_b = a.astype(np.float64), b.astype(np.float64)
    mpmath.mp.prec = 200
    rows = list(zip(wide_a.tolist(), wide_b.tolist(), strict=True))
    wants = {name: [grid.wanted(name, x, y) for x, y in rows] for name in BINARY}
    for device in krn.devices():
        out = np.zeros((len(BINARY), a.size), grid.dtype)
        pairs[device](a, b, out)
        for row, name in enumerate(BINARY):
            first, second = a.view(np.uint8), b.view(np.uint8)
            signed = (first & ~np.uint8(grid.sign)) | (second & np.uint8(grid.sign))
            wrong = differing(out[row], signed if name == "copysign" else wants[name])
            shown = [(wide_a[i], wide_b[i], float(out[row][i]), wants[name][i]) for i in wrong[:4]]
            assert not wrong, (device.target.arch, label, name, len(wrong), shown)


@pytest.mark.parametrize("label", list(GRIDS))
def test_a_tile_of_narrow_floats_computes_each_element_as_a_scalar_does_on_every_device(label: str) -> None:
    grid = Grid(label)
    rng = np.random.default_rng(17)
    a = rng.integers(0, 1 << grid.bits, (8, 64)).astype(np.uint8).view(grid.dtype)
    b = rng.integers(0, 1 << grid.bits, (8, 64)).astype(np.uint8).view(grid.dtype)
    for device in krn.devices():
        total, root, less = np.zeros_like(a), np.zeros_like(a), np.zeros(a.shape, np.bool_)
        tiled[device](a, b, total, root, less)
        out, by_float32 = np.zeros((4, a.size), grid.dtype), np.zeros((4, a.size), grid.dtype)
        order = np.zeros((6, a.size), np.bool_)
        operators[device](a.ravel(), b.ravel(), out, by_float32, order)
        roots, negated = np.zeros((len(UNARY), a.size), grid.dtype), np.zeros(a.size, grid.dtype)
        functions[device](a.ravel(), roots, negated)
        assert not differing(total.ravel(), out[0].view(np.uint8)), (device.target.arch, label, "sum")
        assert not differing(root.ravel(), roots[0].view(np.uint8)), (device.target.arch, label, "sqrt")
        assert np.array_equal(less.ravel(), order[0]), (device.target.arch, label, "order")


def test_an_element_of_a_vector_packed_2_codes_to_a_byte_computes_as_an_f4e2m1_on_every_device() -> None:
    grid = Grid("f4e2m1")
    a, b = all_pairs(grid)
    for device in krn.devices():
        total, root = np.zeros_like(a), np.zeros_like(a)
        unpacked[device](a, b, total, root)
        out, by_float32 = np.zeros((4, a.size), grid.dtype), np.zeros((4, a.size), grid.dtype)
        operators[device](a, b, out, by_float32, np.zeros((6, a.size), np.bool_))
        roots = np.zeros((len(UNARY), a.size), grid.dtype)
        functions[device](a, roots, np.zeros_like(a))
        assert not differing(total, out[0].view(np.uint8)), (device.target.arch, "packed sum")
        assert not differing(root, roots[0].view(np.uint8)), (device.target.arch, "packed sqrt")


def test_a_function_with_no_table_and_a_fused_product_are_refused_by_name_on_every_device() -> None:
    x = np.ones(4, ml_dtypes.float8_e4m3fn)
    for device in krn.devices():
        for probe, name in ((unlisted, "sinpi"), (fused, "fma")):
            with pytest.raises(TargetError, match=f"{name} has no table for f8e4m3fn") as refusal:
                probe[device](x, np.zeros_like(x))
            assert ".to(T.f32)" in str(refusal.value), (device.target.arch, str(refusal.value))
