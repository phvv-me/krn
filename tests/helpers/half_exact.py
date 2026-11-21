"""What the half precision forms should give, for tests/integration/test_half_forms.py.

A reference here is an exact value placed on the grid of `f16` or `bf16` by comparing fractions
(tests/helpers/exact_grid.py), never a float computation rounded twice: the sum, the product, the quotient and the
fused product of halves are fractions, and a function of one value is mpmath's at 120 bits, which is far past the
middle of 2 neighbors of a grid of 11 bits. NumPy gives the result of an operand that is not finite, and IEEE 754
the sign of an exact zero. The operands are seeded codes with the edge values of each type in front: the zeros, the
smallest and the largest values, the ends of the subnormals, one, the infinities and a NaN.
"""

import math
import operator
from collections.abc import Callable, Sequence
from fractions import Fraction

import ml_dtypes
import mpmath
import numpy as np

from krn.runtime.host import Device

from .exact_grid import Grid, nearest, step, toward

GRIDS = (np.float16, ml_dtypes.bfloat16)  # f16 and bf16, as their host types
EDGES = {
    "float16": (0x0000, 0x0001, 0x03FF, 0x0400, 0x3BFF, 0x3C00, 0x3C01, 0x7BFF, 0x7C00, 0x7E00),
    "bfloat16": (0x0000, 0x0001, 0x007F, 0x0080, 0x3F7F, 0x3F80, 0x3F81, 0x7F7F, 0x7F80, 0x7FC0),
}
SIDES = {"rd": "down", "ru": "up", "rz": "zero"}
EXACT: dict[str, Callable[[Fraction, Fraction], Fraction]] = {
    "add": operator.add,
    "sub": operator.sub,
    "mul": operator.mul,
    "div": operator.truediv,
}
ONE = mpmath.mpf(1)


def _gelu(x: np.float64) -> np.float64:
    """x times the standard normal distribution at x in float64, near enough to tell a zero from a tiny result.

    Minus infinity times the zero of the distribution is a NaN, as the float bodies of `gelu` give."""
    return np.float64(0.5 * x * math.erfc(-x / math.sqrt(2.0)))


# the function of one value by its name, as mpmath computes it and as NumPy does for the operands mpmath has no
# real value for
FUNCTIONS: dict[str, tuple[Callable[[mpmath.mpf], mpmath.mpf], Callable[[np.float64], np.float64]]] = {
    "gelu": (lambda x: x * mpmath.ncdf(x), _gelu),
    "sigmoid": (lambda x: ONE / (ONE + mpmath.exp(-x)), lambda x: 1.0 / (1.0 + np.exp(-x))),
    "silu": (lambda x: x / (ONE + mpmath.exp(-x)), lambda x: x / (1.0 + np.exp(-x))),
    "softplus": (lambda x: mpmath.log1p(mpmath.exp(x)), lambda x: np.logaddexp(0.0, x)),
    "sqrt": (mpmath.sqrt, np.sqrt),
    "recip": (lambda x: ONE / x, np.reciprocal),
    "exp": (mpmath.exp, np.exp),
    "log": (mpmath.log, np.log),
    "sin": (mpmath.sin, np.sin),
    "cos": (mpmath.cos, np.cos),
    "tanh": (mpmath.tanh, np.tanh),
    "atanh": (mpmath.atanh, np.arctanh),
    "cbrt": (lambda x: mpmath.sign(x) * mpmath.cbrt(abs(x)), np.cbrt),
    "erf": (mpmath.erf, lambda x: np.float64(math.erf(x))),
    "rsqrt": (lambda x: ONE / mpmath.sqrt(x), lambda x: 1.0 / np.sqrt(x)),
}


def codes(grid: Grid, seed: int, count: int) -> np.ndarray:
    """Seeded values of a half type with its edge values of both signs in front: the dtype `grid`, shape (n,)."""
    edges = np.array(EDGES[np.dtype(grid).name], np.uint16)
    drawn = np.random.default_rng(seed).integers(0, 65536, count).astype(np.uint16)
    return np.concatenate([edges, edges | 0x8000, drawn]).view(grid)


def pairs(grid: Grid, seed: int, count: int) -> tuple[np.ndarray, np.ndarray]:
    """Pairs of values of a half type: every pair of its edge values, seeded pairs, and seeded pairs of nearly one
    size, whose sums cancel. 2 arrays of the dtype `grid` and one shape (n,)."""
    edges = codes(grid, seed, 0).view(np.uint16)
    drawn = np.random.default_rng(seed).integers(0, 65536, (3, count)).astype(np.uint16)
    near = drawn[0] ^ (drawn[2] & 0x80FF)  # the sign and the low bits of the first, changed
    first = np.concatenate([np.repeat(edges, edges.size), drawn[0], drawn[0]])
    second = np.concatenate([np.tile(edges, edges.size), drawn[1], near])
    return first.view(grid), second.view(grid)


def triples(grid: Grid, seed: int, count: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Triples of values of a half type: every triple of 6 edge values, seeded triples, and seeded triples whose
    third value is near minus the product of the others. 3 arrays of the dtype `grid` and one shape (n,)."""
    edges = codes(grid, seed, 0).view(np.uint16)[[0, 3, 5, 7, 8, 15]]
    mesh = np.array(np.meshgrid(edges, edges, edges)).reshape(3, -1)
    drawn = np.random.default_rng(seed).integers(0, 65536, (4, count)).astype(np.uint16)
    with np.errstate(all="ignore"):
        product = drawn[0].view(grid).astype(np.float64) * drawn[1].view(grid).astype(np.float64)
        near = (-product).astype(grid).view(np.uint16) ^ (drawn[3] & 3)
    last = np.concatenate([mesh[2], drawn[2], near])
    first, second = (np.concatenate([mesh[k], drawn[k], drawn[k]]) for k in range(2))
    return first.view(grid), second.view(grid), last.view(grid)


def asked(device: Device, *values: np.ndarray) -> np.ndarray:
    """Which elements a device is asked for: all of them, but for a subnormal value on a target that flushes them.

    The first of `values` is of a half dtype, whose smallest normal value is the limit; each is an operand or a
    float64 result of one shape (n,). The answer is bool of shape (n,)."""
    tiny = float(ml_dtypes.finfo(values[0].dtype).tiny) if device.target.denormal_flushes else 0.0
    sizes = [np.abs(value.astype(np.float64)) for value in values]
    return ~np.any([(size > 0) & (size < tiny) for size in sizes], axis=0)


def _line(values: np.ndarray) -> np.ndarray:
    """The codes of halves as integers along the number line: the size bits, negated below zero."""
    bits = values.view(np.uint16).astype(np.int64)
    return np.where(bits & 0x8000, -(bits & 0x7FFF), bits & 0x7FFF)


def places(got: np.ndarray, wants: Sequence[np.floating]) -> np.ndarray:
    """How many codes of the half type each result lies from its wanted value.

    got: a half dtype, shape (n,); wants: n values of that dtype. The answer is int64 of shape (n,), zero where both
    are NaN and between zeros of either sign."""
    wanted = np.array(wants, dtype=got.dtype)
    both = np.isnan(got.astype(np.float64)) & np.isnan(wanted.astype(np.float64))
    return np.where(both, 0, np.abs(_line(got) - _line(wanted)))


def plain(name: str, *operands: np.ndarray) -> np.ndarray:
    """The operation `name` (`add`, `sub`, `mul`, `div` or `fma`, a mode after it ignored) in float64, which tells a
    result in the subnormal range of a half from one outside it.

    operands: 2 or 3 arrays of a half dtype and one shape (n,). The result is float64 of shape (n,)."""
    wide = [operand.astype(np.float64) for operand in operands]
    with np.errstate(all="ignore"):
        if name.startswith("fma"):
            return wide[0] * wide[1] + wide[2]
        return {"add": np.add, "sub": np.subtract, "mul": np.multiply, "div": np.divide}[name[:3]](*wide)


def _fraction(value: mpmath.mpf) -> Fraction:
    sign, size, exponent, _ = value._mpf_
    return Fraction(-int(size) if sign else int(size)) * Fraction(2) ** int(exponent)


def function(grid: Grid, name: str, operands: np.ndarray) -> list[np.floating]:
    """The function `name` of each half of `operands`, the exact value rounded once: to nearest, or toward the side
    a name such as `sqrt_rd` ends in.

    operands: the dtype `grid`, shape (n,). mpmath gives a finite nonzero result of a finite operand, and NumPy
    in float64 every other: an infinity, a zero with its sign, a NaN."""
    base, _, side = name.partition("_")
    exact, plain = FUNCTIONS[base]
    wants = []
    with np.errstate(all="ignore"), mpmath.workprec(120):
        for operand in operands.astype(np.float64):
            near = plain(operand)
            if not (np.isfinite(operand) and np.isfinite(near)) or near == 0 or operand == 0:
                wants.append(grid(near))
                continue
            value = _fraction(exact(mpmath.mpf(float(operand))))
            wants.append(toward(value, grid, SIDES[side]) if side else nearest(value, grid))
    return wants


def _zero(grid: Grid, negative: bool) -> np.floating:
    return grid(-0.0) if negative else grid(0.0)


def directed(grid: Grid, name: str, first: np.ndarray, second: np.ndarray) -> list[np.floating]:
    """The operation of `name`, such as `mul_ru`, on each pair of halves: the exact result rounded toward its side.

    first, second: the dtype `grid`, shape (n,). An exact zero sum is -0 toward minus infinity unless both terms
    are +0, and +0 otherwise unless both are -0; a zero product or quotient has the sign of its operands."""
    operation, side = name.split("_")
    wants = []
    for x, y in zip(first.astype(np.float64), second.astype(np.float64), strict=True):
        if not (np.isfinite(x) and np.isfinite(y)) or (operation == "div" and y == 0):
            with np.errstate(all="ignore"):
                wants.append(grid({"add": x + y, "sub": x - y, "mul": x * y, "div": np.divide(x, y)}[operation]))
            continue
        exact = EXACT[operation](Fraction(float(x)), Fraction(float(y)))
        term = -y if operation == "sub" else y
        both = np.signbit(x) and np.signbit(term) if side != "rd" else np.signbit(x) or np.signbit(term)
        signed = np.signbit(x) != np.signbit(y) if operation in ("mul", "div") else both
        wants.append(toward(exact, grid, SIDES[side]) if exact else _zero(grid, bool(signed)))
    return wants


def fused(grid: Grid, side: str, operands: tuple[np.ndarray, np.ndarray, np.ndarray]) -> list[np.floating]:
    """a * b + c of each triple of halves with one rounding: to nearest for an empty `side`, else toward it.

    operands: 3 arrays of the dtype `grid` and one shape (n,). An exact zero is -0 where the product and c are
    both negative, and where they differ toward minus infinity. An operand that is not finite gives c where the
    product is finite, and else what float64 gives."""
    wants = []
    for x, y, z in zip(*(operand.astype(np.float64) for operand in operands), strict=True):
        if not (np.isfinite(x) and np.isfinite(y) and np.isfinite(z)):
            with np.errstate(all="ignore"):
                wants.append(grid(z if np.isfinite(x) and np.isfinite(y) else x * y + z))
            continue
        exact = Fraction(float(x)) * Fraction(float(y)) + Fraction(float(z))
        crossed, under = bool(np.signbit(x) != np.signbit(y)), bool(np.signbit(z))
        negative = (crossed and under) or (side == "rd" and crossed != under)
        placed = toward(exact, grid, SIDES[side]) if side else nearest(exact, grid)
        wants.append(placed if exact else _zero(grid, negative))
    return wants


def _root(grid: Grid, total: Fraction) -> np.floating:
    """The square root of a positive fraction rounded once to nearest on `grid`, found by comparing squares."""
    with np.errstate(all="ignore"):
        low = grid(min(float(np.sqrt(float(total))), float(ml_dtypes.finfo(grid).max)))
    while Fraction(float(low)) ** 2 > total:
        low = step(low, up=False)
    while not np.isinf(above := step(low, up=True)) and Fraction(float(above)) ** 2 <= total:
        low = above
    high = step(low, up=True)
    past = 2 * Fraction(float(low)) - Fraction(float(step(low, up=False)))  # where the grid would go on past its end
    middle = (Fraction(float(low)) + (past if np.isinf(high) else Fraction(float(high)))) ** 2 / 4
    even = int(np.array(low).view(np.uint16)) % 2 == 0
    return low if total < middle or (total == middle and even) or Fraction(float(low)) ** 2 == total else high


def length(grid: Grid, first: np.ndarray, second: np.ndarray) -> list[np.floating]:
    """sqrt(x * x + y * y) of each pair of halves with one rounding: the exact sum of the squares, and its root placed
    on the grid by comparing squares.

    first, second: the dtype `grid`, shape (n,). An infinity beside anything is an infinity, and else a NaN a NaN."""
    wants = []
    for x, y in zip(first.astype(np.float64), second.astype(np.float64), strict=True):
        total = Fraction(float(x)) ** 2 + Fraction(float(y)) ** 2 if np.isfinite(x) and np.isfinite(y) else None
        if total is None:
            wants.append(grid(np.inf) if np.isinf(x) or np.isinf(y) else grid(np.nan))
        else:
            wants.append(_root(grid, total) if total else grid(0.0))
    return wants
