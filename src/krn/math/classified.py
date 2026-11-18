"""The test of a value's IEEE 754 classes, built from its bits: `math.is_(x, T.nan | T.inf)`.

The bits of a float without its sign, read as an unsigned integer, put the classes in order: zero, the subnormals, the
normals, infinity, the signaling NaNs and the quiet NaNs. With the sign folded in (the complement of a negative value,
the sign bit set on any other) both signs lie on one axis, from the negative quiet NaNs up to the positive ones. A
union of classes is a set of intervals of that axis, so a test is one unsigned comparison or 2 for each run of
neighbors, and a test that asks the same of both signs never reads the sign. No float arithmetic is involved, so a
device that reads a subnormal as zero (the Apple GPU) still reports it as a subnormal.
"""

import math
import sys
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

from .._internals.operation import Services, compose, declaration, missing
from ..compiler.dtypes import (
    BF16,
    C32,
    C64,
    C128,
    F16,
    F32,
    F64,
    INTEGERS,
    PY_FLOAT,
    PY_INT,
    SUB_BYTE_INTEGERS,
    U1,
    Dtype,
    Kind,
    uint,
)
from ..compiler.ir import Binary, Bitcast, Const, Expr, Fn, Math, Op, Select, TileType
from ..errors import CaptureError, Span
from ..facts.targets import Target
from ..frontend.declarations import intercepted_by_capture
from ..types.classes import Class
from ..types.numbers.integer import u1
from ..types.numbers.scalar import Scalar

SIDED = ("ZERO", "SUBNORMAL", "NORMAL", "INFINITY")  # the classes with a sign, by growing magnitude
FLOATS = ((16, 10), (16, 7), (32, 23), (64, 52))  # the bits and the fraction bits of f16, bf16, f32 and f64
WHOLE = {  # which of negative, zero and positive an integer test accepts, then the comparison with zero that says so
    (True, True, False): Op.LE,
    (True, False, True): Op.NE,
    (False, True, True): Op.GE,
    (True, False, False): Op.LT,
    (False, True, False): Op.EQ,
    (False, False, True): Op.GT,
}


def _held(classes: Class, side: str) -> list[bool]:
    """Whether `classes` holds each class of one sign, by growing magnitude.

    A NaN has no side, so the 2 kinds of NaN count for both."""
    return [
        *(Class[f"{side}_{name}"] in classes for name in SIDED),
        Class.SIGNALING_NAN in classes,
        Class.QUIET_NAN in classes,
    ]


def _literal(value: float) -> Class:
    """The class of a Python number: a whole number, or a float64."""
    if value != value:
        return Class.QUIET_NAN
    whole = isinstance(value, int)
    side = "NEGATIVE" if value < 0 or (not whole and math.copysign(1.0, value) < 0) else "POSITIVE"
    size = abs(value)
    least = 1 if whole else sys.float_info.min
    kind = "ZERO" if size == 0 else "INFINITY" if size == math.inf else "NORMAL" if size >= least else "SUBNORMAL"
    return Class[f"{side}_{kind}"]


def _runs(held: Sequence[bool], starts: Sequence[int]) -> Iterator[tuple[int, int]]:
    """The intervals of the axis that the held classes cover, neighbors joined.

    Each is a first value and an end; `starts` holds where each class starts and where the last one ends."""
    low = None
    for index, inside in enumerate([*held, False]):
        if inside and low is None:
            low = starts[index]
        if not inside and low is not None:
            yield low, starts[index]
            low = None


def _starts(dtype: Dtype) -> list[int]:
    """Where each class starts among the magnitudes of a float type, and where the last one ends."""
    infinity = ((1 << (dtype.bits - 1 - dtype.man)) - 1) << dtype.man
    return [0, 1, 1 << dtype.man, infinity, infinity + 1, infinity | 1 << (dtype.man - 1), 1 << (dtype.bits - 1)]


@dataclass(frozen=True)
class _Test:
    """One class test as it is built: the call's services, the classes asked, and the shape and span of the result."""

    lower: Services
    classes: Class
    shape: tuple[int, ...] | None
    span: Span

    def of(self, x: Expr) -> Expr:
        """Whether each element of `x` is in the classes."""
        dtype = x.dtype
        part = dtype.part if dtype.part is not None else dtype
        if dtype.is_int:
            return self._whole(x)
        if not part.is_float or (part.bits, part.man) not in FLOATS:
            raise CaptureError(
                self.span,
                f"`is_` reads the classes of f16, bf16, f32, f64, a complex value of them and the integers, got "
                f"{x.type}: convert it with .to(T.f32)",
            )
        negative, positive = _held(self.classes, "NEGATIVE"), _held(self.classes, "POSITIVE")
        if negative == positive:  # the sign does not matter: the axis is the magnitude
            axis = self._larger(x, part) if dtype.is_complex else self._magnitude(x, part)
            return self._any(axis, list(_runs(positive, _starts(part))), 1 << (part.bits - 1))
        if dtype.is_complex:
            reason = f"a complex value has no sign, so `is_` of {x.type} takes classes of both signs: test a part"
            raise CaptureError(self.span, reason)
        return self._either_side(x, part, negative, positive)

    def _any(self, axis: Expr, runs: Sequence[tuple[int, int]], top: int) -> Expr:
        """Whether the axis value lies in one of the runs; `top` is the end of the axis."""
        if not runs:
            return self._compare(Op.NE, axis, axis)  # no class: never
        held = self.lower.temporary(axis) if len(runs) > 1 else axis
        result = self._within(held, *runs[0], top)
        for low, high in runs[1:]:
            result = Binary(self._lanes(U1), Op.OR, result, self._within(held, low, high, top), span=self.span)
        return result

    def _compare(self, op: Op, left: Expr, right: Expr) -> Expr:
        return Binary(self._lanes(U1), op, left, right, span=self.span)

    def _lanes(self, dtype: Dtype) -> TileType | Dtype:
        return TileType(dtype, self.shape) if self.shape is not None else dtype

    def _either_side(self, x: Expr, part: Dtype, negative: Sequence[bool], positive: Sequence[bool]) -> Expr:
        """The test of a float whose classes differ by sign, on the axis that holds both signs."""
        sign, starts = 1 << (part.bits - 1), _starts(part)
        mirrored = [sign - start for start in reversed(starts)]  # the negative classes, from the quiet NaNs to -0
        lifted = [sign + start for start in starts]
        runs = _runs([*reversed(negative), *positive], [*mirrored, *lifted[1:]])
        return self._any(self._signed(x, part), list(runs), 2 * sign)

    def _larger(self, x: Expr, part: Dtype) -> Expr:
        """The magnitude that gives a complex value its class.

        It is infinity when a part is infinite, as C reads a complex infinity whatever the other part is, and
        otherwise the larger of the 2 parts' magnitudes: a NaN part makes a NaN, 2 zeros make a zero, and any other
        value has the class of its larger part."""
        unsigned = uint(part.bits)
        end = Const(unsigned, _starts(part)[3], span=self.span)
        real, imag = (
            self.lower.temporary(self._magnitude(Math(self._lanes(part), fn, (x,), span=self.span), part))
            for fn in (Fn.REAL, Fn.IMAG)
        )
        larger = Select(self._lanes(unsigned), self._compare(Op.GT, real, imag), real, imag, span=self.span)
        endless = Binary(
            self._lanes(U1),
            Op.OR,
            self._compare(Op.EQ, real, end),
            self._compare(Op.EQ, imag, end),
            span=self.span,
        )
        return Select(self._lanes(unsigned), endless, end, larger, span=self.span)

    def _magnitude(self, x: Expr, part: Dtype) -> Expr:
        """The bits of a float without its sign, as an unsigned integer of its width."""
        unsigned = uint(part.bits)
        clear = Const(unsigned, (1 << (part.bits - 1)) - 1, span=self.span)
        bits = Bitcast(self._lanes(unsigned), x, span=self.span)
        return Binary(self._lanes(unsigned), Op.AND, bits, clear, span=self.span)

    def _signed(self, x: Expr, part: Dtype) -> Expr:
        """The bits of a float on the axis of both signs.

        A negative value is complemented, and any other has its sign bit set."""
        unsigned, sign = uint(part.bits), 1 << (part.bits - 1)
        lanes = self._lanes(unsigned)
        bits = self.lower.temporary(Bitcast(lanes, x, span=self.span))
        flipped = Binary(lanes, Op.XOR, bits, Const(unsigned, 2 * sign - 1, span=self.span), span=self.span)
        raised = Binary(lanes, Op.XOR, bits, Const(unsigned, sign, span=self.span), span=self.span)
        below = self._compare(Op.GE, bits, Const(unsigned, sign, span=self.span))
        return Select(lanes, below, flipped, raised, span=self.span)

    def _whole(self, x: Expr) -> Expr:
        """The test of an integer, which is negative, zero or positive.

        So it is zero or a normal number, and never any other class."""
        signed = x.dtype.kind is Kind.SINT
        accepted = (
            signed and Class.NEGATIVE_NORMAL in self.classes,
            Class.POSITIVE_ZERO in self.classes,
            Class.POSITIVE_NORMAL in self.classes,
        )
        if (not signed and accepted[1:] == (True, True)) or all(accepted):
            return self._compare(Op.EQ, x, x)
        if not any(accepted):
            return self._compare(Op.NE, x, x)
        return self._compare(WHOLE[accepted], x, Const(x.dtype, 0, span=self.span))

    def _within(self, axis: Expr, low: int, high: int, top: int) -> Expr:
        """Whether the axis value lies in [low, high), in the fewest comparisons."""
        unsigned = axis.dtype
        if low == 0 and high == top:
            return self._compare(Op.EQ, axis, axis)
        if low == 0:
            return self._compare(Op.LT, axis, Const(unsigned, high, span=self.span))
        if high == top:
            return self._compare(Op.GE, axis, Const(unsigned, low, span=self.span))
        if high == low + 1:
            return self._compare(Op.EQ, axis, Const(unsigned, low, span=self.span))
        moved = Binary(axis.type, Op.WSUB, axis, Const(unsigned, low, span=self.span), span=self.span)
        return self._compare(Op.LT, moved, Const(unsigned, high - low, span=self.span))


def _built(lower: Services, operands: tuple[Expr, ...], shape: tuple[int, ...] | None, span: Span) -> Expr:
    """Whether each element of the first operand is in the classes the second, a constant, names."""
    x, word = operands
    if not isinstance(word, Const) or word.dtype != PY_INT:
        raise CaptureError(span, "`is_` takes its classes as a constant of krn.types, such as `T.nan | T.inf`")
    classes = Class(word.value)
    if isinstance(x, Const) and x.dtype.is_py:  # a literal has its class when the kernel is captured
        return Const(U1, _literal(x.value) in classes, span=span)
    return _Test(lower, classes, shape, span).of(lower.temporary(x))  # held: an operand is read once


@compose(
    _built,
    Target,
    operands=frozenset({F16, BF16, F32, F64, C32, C64, C128, PY_INT, PY_FLOAT, *SUB_BYTE_INTEGERS}) | INTEGERS,
)
@missing(instead="is_ reads the classes of a float, a complex value or an integer: convert the value with .to(T.f32)")
@declaration
def is_[S: Scalar](x: S, word: int) -> u1:
    """Whether `x` is in the classes whose flag value is the constant `word`.

    It is the operation that `math.is_` selects."""
    intercepted_by_capture("math.is_")
