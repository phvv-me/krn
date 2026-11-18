"""A float of 8 bits or fewer, and a complex value of one byte, compute in their own type on every device.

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
are refused by name with the conversion to write.

`c8`, the complex value of 2 `f4e2m1` parts in one byte, computes by tables of its byte: every pair of bytes under
`+ - * /` is held to the exact fraction with each part placed on the grid of an `f4e2m1`, and the sign functions to
the sign bits of the 2 codes."""

import math as host
from collections.abc import Callable, Sequence
from fractions import Fraction

import ml_dtypes
import mpmath
import numpy as np
import pytest

import krn
from krn.errors import TargetError

from ..kernels import tabled_callers as callers

GRIDS = {
    "f8e4m3fn": ml_dtypes.float8_e4m3fn,
    "f8e5m2": ml_dtypes.float8_e5m2,
    "f6e2m3": ml_dtypes.float6_e2m3fn,
    "f6e3m2": ml_dtypes.float6_e3m2fn,
    "f4e2m1": ml_dtypes.float4_e2m1fn,
}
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
# NumPy's function of each name: the special values and the sign of a zero result, which mpmath does not keep, and
# the 6 comparisons
IEEE: dict[str, Callable[..., np.float64]] = {
    "add": np.add, "sub": np.subtract, "mul": np.multiply, "div": np.divide, "sqrt": np.sqrt, "cbrt": np.cbrt,
    "square": np.square, "recip": np.reciprocal, "rsqrt": lambda x: 1.0 / np.sqrt(x), "exp": np.exp, "exp2": np.exp2,
    "expm1": np.expm1, "log": np.log, "log2": np.log2, "log10": np.log10, "log1p": np.log1p, "sin": np.sin,
    "cos": np.cos, "tan": np.tan, "asin": np.arcsin, "acos": np.arccos, "atan": np.arctan, "sinh": np.sinh,
    "cosh": np.cosh, "tanh": np.tanh, "asinh": np.arcsinh, "acosh": np.arccosh, "atanh": np.arctanh,
    "erf": lambda x: np.float64(host.erf(x)), "erfc": lambda x: np.float64(host.erfc(x)),
    "expit": lambda x: 1.0 / (1.0 + np.exp(-x)), "floor": np.floor, "ceil": np.ceil, "trunc": np.trunc,
    "rint": np.rint, "abs": np.abs, "sign": np.sign, "pow": np.power, "atan2": np.arctan2, "hypot": np.hypot,
    "copysign": np.copysign, "fmax": np.fmax, "fmin": np.fmin, "fmod": np.fmod, "lt": np.less,
    "le": np.less_equal, "gt": np.greater, "ge": np.greater_equal, "eq": np.equal, "ne": np.not_equal,
}  # fmt: skip
NIBBLES = np.dtype([("nibbles", np.uint8)])  # the host array of a `T.c8` tensor: both codes of a value in one byte


class Grid:
    """The values of a narrow float type by code, read from ml_dtypes, and the code a real number rounds to."""

    def __init__(self, label: str) -> None:
        mpmath.mp.prec = 200
        self.label, self.dtype, self.bits = label, GRIDS[label], int(label[1])
        self.values = np.arange(1 << self.bits, dtype=np.uint8).view(self.dtype).astype(np.float64)
        sizes = self.values[: 1 << (self.bits - 1)]
        self.largest = int(np.flatnonzero(np.isfinite(sizes)).max())
        self.nan = int(np.flatnonzero(np.isnan(sizes)).max()) if np.isnan(sizes).any() else self.largest
        self.sizes = [mpmath.mpf(float(size)) for size in sizes[: self.largest + 1]]
        self.sign = 1 << (self.bits - 1)

    def codes(self) -> np.ndarray:
        """Every code of the type, as an array of its dtype and shape (2**bits,)."""
        return np.arange(1 << self.bits, dtype=np.uint8).view(self.dtype)

    def drawn(self, seed: int, shape: tuple[int, ...]) -> np.ndarray:
        """Seeded codes of the type, as an array of its dtype and the shape `shape`."""
        return np.random.default_rng(seed).integers(0, 1 << self.bits, shape).astype(np.uint8).view(self.dtype)

    def expected(self, names: Sequence[str], *operands: np.ndarray) -> dict[str, list[int]]:
        """The code each function of `names` should give for each row of operands.

        operands: one array of the dtype of the type and shape (n,) an operand."""
        rows = list(zip(*[operand.view(np.uint8).tolist() for operand in operands], strict=True))
        return {name: [self.wanted(name, *row) for row in rows] for name in names}

    def functioned(self, device: krn.host.Device, codes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The results of `callers.functions` on a device.

        codes: the dtype of the type, shape (n,). The results are the functions of `UNARY`, shape (rows, n), and the
        negation, shape (n,), both of the dtype of the type."""
        out, negated = np.zeros((len(UNARY), codes.size), self.dtype), np.zeros(codes.size, self.dtype)
        callers.functions[device](codes, out, negated)
        return out, negated

    def operated(self, device: krn.host.Device, first: np.ndarray, second: np.ndarray) -> tuple[np.ndarray, ...]:
        """The results of `callers.operators` on a device, each of shape (rows, n).

        first, second: the dtype of the type, shape (n,). The 3 results are the 4 operators in the type, the same by
        float32, both of the dtype of the type, and the 6 comparisons as bool."""
        out, by_float32 = np.zeros((4, first.size), self.dtype), np.zeros((4, first.size), self.dtype)
        order = np.zeros((6, first.size), np.bool_)
        callers.operators[device](first, second, out, by_float32, order)
        return out, by_float32, order

    def pairs(self) -> tuple[np.ndarray, np.ndarray]:
        """Every pair of codes of the type: 2 arrays of its dtype and shape (4**bits,)."""
        codes = self.codes()
        return np.repeat(codes, codes.size), np.tile(codes, codes.size)

    def placed(self, exact: mpmath.mpf, *, negative: bool) -> int:
        """The code of the value nearest the real number `exact`.

        A tie goes to the even code and a value past the range to the largest finite one; `negative` sets the sign
        bit."""
        size = abs(exact)
        below = max(code for code, held in enumerate(self.sizes) if held <= size)
        above = min(below + 1, self.largest)
        low, high = size - self.sizes[below], self.sizes[above] - size
        nearer = below if low < high or (low == high and below % 2 == 0) or below == self.largest else above
        return nearer | (self.sign if negative else 0)

    def wanted(self, name: str, *codes: int) -> int:
        """The code of the function or the operator `name` of operands given by their codes.

        The sign functions act on the sign bit of a code alone, so an infinity and a NaN keep their other bits. Any
        other result is mpmath's value placed on the grid, with NumPy's value for a special one, for a zero, whose
        sign IEEE 754 gives, and for a function of a signed zero, which mpmath does not hold."""
        if name in ("abs", "copysign"):
            return (codes[0] & ~self.sign) | (codes[-1] & self.sign if name == "copysign" else 0)
        operands = [float(self.values[code]) for code in codes]
        with np.errstate(all="ignore"):
            ieee = float(IEEE[name](*[np.float64(operand) for operand in operands]))
        if ieee != ieee:
            return self.nan
        if not np.isfinite(ieee) or ieee == 0 or not np.isfinite(operands).all() or 0.0 in operands:
            return self.placed(mpmath.mpf(min(abs(ieee), float(self.sizes[-1]))), negative=bool(np.signbit(ieee)))
        exact = EXACT[name](*[mpmath.mpf(operand) for operand in operands])
        return self.placed(mpmath.re(exact), negative=bool(np.signbit(ieee)))


def differing(got: np.ndarray, wants: list[int] | np.ndarray) -> list[int]:
    """The indices where the codes of 2 arrays differ.

    got: a narrow float dtype or uint8, shape (n,). wants: uint8 codes or a list of them, shape (n,)."""
    return np.flatnonzero(got.view(np.uint8) != np.asarray(wants, np.uint8)).tolist()


def byte_pairs() -> tuple[np.ndarray, np.ndarray]:
    """Every pair of `c8` values: 2 arrays of the dtype `NIBBLES` and shape (65536,)."""
    codes = np.arange(256, dtype=np.uint8)
    first, second = np.zeros(65536, NIBBLES), np.zeros(65536, NIBBLES)
    first["nibbles"], second["nibbles"] = np.repeat(codes, 256), np.tile(codes, 256)
    return first, second


def computed_bytes(device: krn.host.Device, first: np.ndarray, second: np.ndarray) -> tuple[np.ndarray, ...]:
    """The results of `callers.computed_in_a_byte` on a device, as uint8 arrays.

    first, second: the dtype `NIBBLES`, shape (n,). The results are the 4 operators, shape (4, n), the negation and
    the conjugate of `first`, shape (2, n), and whether each pair is equal, bool of shape (n,)."""
    out, turned = np.zeros(4 * first.size, NIBBLES), np.zeros(2 * first.size, NIBBLES)
    same = np.zeros(first.size, np.bool_)
    callers.computed_in_a_byte[device](first, second, out, turned, same)
    return out["nibbles"].reshape(4, -1), turned["nibbles"].reshape(2, -1), same


def exact_byte(grid: Grid, operation: str, first: int, second: int, found: int) -> int:
    """The byte of `first operation second` for 2 bytes of `c8`.

    Each part is the exact fraction placed on the grid of an `f4e2m1`. A part that is exactly zero takes the sign of
    `found`, the byte a device gave: IEEE 754 fixes that sign and a fraction does not hold it."""
    ar, ai, br, bi = (Fraction(float(grid.values[code])) for code in (first & 15, first >> 4, second & 15, second >> 4))
    scale = br * br + bi * bi
    real, imag = {
        "add": (ar + br, ai + bi),
        "sub": (ar - br, ai - bi),
        "mul": (ar * br - ai * bi, ar * bi + ai * br),
        "div": ((ar * br + ai * bi) / (scale or 1), (ai * br - ar * bi) / (scale or 1)),
    }[operation]
    signs = (bool(found & 8) if real == 0 else real < 0, bool(found & 0x80) if imag == 0 else imag < 0)
    low = grid.placed(mpmath.mpf(real.numerator) / real.denominator, negative=signs[0])
    return low | grid.placed(mpmath.mpf(imag.numerator) / imag.denominator, negative=signs[1]) << 4


def root_bytes(grid: Grid) -> list[int]:
    """The byte of the square root of each `c8` value, by its byte: mpmath's root with each part placed on the grid.

    NumPy's root gives the sign of each part, which follows the sign of a zero imaginary part across the cut."""
    wants = []
    for byte in range(256):
        parts = float(grid.values[byte & 15]), float(grid.values[byte >> 4])
        root, host = mpmath.sqrt(mpmath.mpc(*parts)), np.sqrt(np.complex128(complex(*parts)))
        low = grid.placed(abs(root.real), negative=bool(np.signbit(host.real)))
        wants.append(low | grid.placed(abs(root.imag), negative=bool(np.signbit(host.imag))) << 4)
    return wants


@pytest.mark.parametrize("label", list(GRIDS))
def test_an_operator_of_narrow_floats_equals_the_float32_route_for_every_pair_on_every_device(label: str) -> None:
    grid = Grid(label)
    first, second = grid.pairs()
    for device in krn.devices():
        out, by_float32, _ = grid.operated(device, first, second)
        for row, name in enumerate(OPERATORS):
            other = differing(out[row], by_float32[row].view(np.uint8))
            assert not other, (device.target.arch, label, name, len(other), other[:3])


@pytest.mark.parametrize("label", list(GRIDS))
def test_an_operator_of_narrow_floats_is_the_exact_result_placed_on_the_grid_on_every_device(label: str) -> None:
    grid = Grid(label)
    first, second = grid.pairs()
    sample = np.random.default_rng(11).choice(first.size, min(first.size, 4096), replace=False)
    wants = grid.expected(OPERATORS, first[sample], second[sample])
    for device in krn.devices():
        out = grid.operated(device, first, second)[0]
        for row, name in enumerate(OPERATORS):
            wrong = differing(out[row][sample], wants[name])
            assert not wrong, (device.target.arch, label, name, len(wrong), sample[wrong[:3]].tolist())


@pytest.mark.parametrize("label", list(GRIDS))
def test_a_comparison_of_narrow_floats_orders_every_pair_as_their_values_on_every_device(label: str) -> None:
    grid = Grid(label)
    first, second = grid.pairs()
    with np.errstate(all="ignore"):
        wants = [IEEE[name](first.astype(np.float64), second.astype(np.float64)) for name in ORDERS]
    for device in krn.devices():
        order = grid.operated(device, first, second)[2]
        for row, name in enumerate(ORDERS):
            assert np.array_equal(order[row], wants[row]), (device.target.arch, label, name)


@pytest.mark.parametrize("label", list(GRIDS))
def test_a_function_of_a_narrow_float_is_its_exact_value_rounded_to_the_type_for_every_code(label: str) -> None:
    grid = Grid(label)
    codes = grid.codes()
    wants = grid.expected(UNARY, codes)
    for device in krn.devices():
        out, negated = grid.functioned(device, codes)
        for row, name in enumerate(UNARY):
            wrong = differing(out[row], wants[name])
            assert not wrong, (device.target.arch, label, name, len(wrong), wrong[:4])
        assert not differing(negated, codes.view(np.uint8) ^ np.uint8(grid.sign)), (device.target.arch, label)


@pytest.mark.parametrize("label", list(GRIDS))
def test_a_function_of_2_narrow_floats_is_its_exact_value_rounded_to_the_type(label: str) -> None:
    grid = Grid(label)
    chosen = np.random.default_rng(13).choice(4**grid.bits, min(4**grid.bits, 4096), replace=False)
    first, second = (operand[chosen] for operand in grid.pairs())
    wants = grid.expected(BINARY, first, second)
    for device in krn.devices():
        out = np.zeros((len(BINARY), first.size), grid.dtype)
        callers.pairs[device](first, second, out)
        for row, name in enumerate(BINARY):
            wrong = differing(out[row], wants[name])
            assert not wrong, (device.target.arch, label, name, len(wrong), wrong[:4])


@pytest.mark.parametrize("label", list(GRIDS))
def test_a_tile_of_narrow_floats_computes_each_element_as_a_scalar_does_on_every_device(label: str) -> None:
    grid = Grid(label)
    first, second = grid.drawn(17, (2, 8, 64))
    for device in krn.devices():
        total, root, less = np.zeros_like(first), np.zeros_like(first), np.zeros(first.shape, np.bool_)
        callers.tiled[device](first, second, total, root, less)
        out, _, order = grid.operated(device, first.ravel(), second.ravel())
        roots = grid.functioned(device, first.ravel())[0]
        assert not differing(total.ravel(), out[0].view(np.uint8)), (device.target.arch, label, "sum")
        assert not differing(root.ravel(), roots[0].view(np.uint8)), (device.target.arch, label, "sqrt")
        assert np.array_equal(less.ravel(), order[0]), (device.target.arch, label, "order")


def test_an_element_of_a_vector_packed_2_codes_to_a_byte_computes_as_an_f4e2m1_on_every_device() -> None:
    grid = Grid("f4e2m1")
    first, second = grid.pairs()
    for device in krn.devices():
        total, root = np.zeros_like(first), np.zeros_like(first)
        callers.unpacked[device](first, second, total, root)
        out = grid.operated(device, first, second)[0]
        roots = grid.functioned(device, first)[0]
        assert not differing(total, out[0].view(np.uint8)), (device.target.arch, "packed sum")
        assert not differing(root, roots[0].view(np.uint8)), (device.target.arch, "packed sqrt")


def test_a_function_with_no_table_and_a_fused_product_are_refused_by_name_on_every_device() -> None:
    codes = np.ones(4, ml_dtypes.float8_e4m3fn)
    for device in krn.devices():
        for probe, name in ((callers.unlisted, "sinpi"), (callers.fused, "fma")):
            with pytest.raises(TargetError, match=f"{name} has no table for f8e4m3fn") as refusal:
                probe[device](codes, np.zeros_like(codes))
            assert ".to(T.f32)" in str(refusal.value), (device.target.arch, str(refusal.value))


@pytest.mark.parametrize("operation", ["add", "sub", "mul", "div"])
def test_a_c8_operator_is_the_exact_result_with_each_part_placed_on_its_grid_on_every_device(operation: str) -> None:
    grid = Grid("f4e2m1")
    first, second = byte_pairs()
    kept = np.flatnonzero((second["nibbles"] & 0x77) != 0) if operation == "div" else np.arange(65536)
    lefts, rights = first["nibbles"][kept].tolist(), second["nibbles"][kept].tolist()
    for device in krn.devices():
        got = computed_bytes(device, first, second)[0][("add", "sub", "mul", "div").index(operation)][kept]
        wants = [exact_byte(grid, operation, *row) for row in zip(lefts, rights, got.tolist(), strict=True)]
        wrong = differing(got, wants)
        assert not wrong, (device.target.arch, operation, len(wrong), [(lefts[i], rights[i]) for i in wrong[:3]])


def test_the_sign_functions_and_the_equality_of_a_c8_act_on_its_2_codes_on_every_device() -> None:
    first, second = byte_pairs()
    values = Grid("f4e2m1").values
    # a zero of either sign is one value, so 2 bytes that differ in the sign of a zero part are equal
    equal = (values[first["nibbles"] & 15] == values[second["nibbles"] & 15]) & (
        values[first["nibbles"] >> 4] == values[second["nibbles"] >> 4]
    )
    for device in krn.devices():
        _, turned, same = computed_bytes(device, first, second)
        assert np.array_equal(turned[0], first["nibbles"] ^ 0x88), (device.target.arch, "negation")
        assert np.array_equal(turned[1], first["nibbles"] ^ 0x80), (device.target.arch, "conjugate")
        assert np.array_equal(same, equal), (device.target.arch, "equality")


def test_a_function_of_a_c8_is_its_table_and_one_without_a_table_is_refused_by_name_on_every_device() -> None:
    held = np.arange(256, dtype=np.uint8).view(NIBBLES)
    wants = root_bytes(Grid("f4e2m1"))
    for device in krn.devices():
        out = np.zeros(256, NIBBLES)
        callers.root_in_a_byte[device](held, out)
        assert not differing(out["nibbles"], wants), device.target.arch
        with pytest.raises(TargetError, match="atan has no table for c8"):
            callers.unlisted_in_a_byte[device](held, np.zeros(256, NIBBLES))
