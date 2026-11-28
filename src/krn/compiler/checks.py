"""The failures of an operation, as IR conditions over the operands of one operation.

A condition holds exactly when its operation fails. It is built from `Binary`, `Unary`, `Cast`, `Reduce` and `Const`, so
every backend evaluates it alike. The builder runs each guard before the operation it checks, so a failing lane raises
before it stores anything. A tile operation has one condition per element, a bool tile of its shape, which a masked
raise reports element by element (see `ir.Raise`).

Plain integer operators wrap, so their conditions are only the failures that stay: a zero divisor, the signed minimum
over -1, a float that is NaN or out of range as an integer, and the row checks. The explicit `checked_*` forms also
check overflow in `+`, `-`, `*`, negation, `<<` and integer conversion, which is what `explicit` asks for.
"""

import math
from dataclasses import dataclass
from functools import reduce

from .._internals.records import Message
from .dtypes import F32, F64, I32, I64, PY_INT, U1, Dtype, Kind, sint, uint
from .ir import (
    Binary,
    Bitcast,
    Cast,
    Const,
    Expr,
    Op,
    Reduce,
    Reduction,
    Serves,
    TileType,
    Truncate,
    Unary,
    Var,
)
from .validity import can_be_invalid, children

INTEGER = (Kind.SINT, Kind.UINT)
DIVISION_BY_ZERO = "integer division or modulo by zero"
NOT_A_NUMBER = "NaN has no integer value"
INFINITY = "infinity has no integer value"
POSITIVE_MULTIPLE = "the alignment multiple is not positive"
EMPTY_MEAN = "mean over a row with no valid element"


type Indexed = tuple[Message, tuple[Expr, ...]]  # a message over the scalars of a failing operation, and their values


@dataclass(frozen=True)
class Check:
    """One failure of an operation: `cond` holds exactly when it fails, and the failure raises `cls` with `message`,
    a constant text or a message over the operation's scalars, such as the index and the extent of an element access."""

    cond: Expr
    cls: type[BaseException]
    message: str | Indexed


def limits(dtype: Dtype) -> tuple[int, int]:
    """The least and greatest value of a fixed-width integer type."""
    if dtype.kind is Kind.SINT:
        return -(1 << (dtype.bits - 1)), (1 << (dtype.bits - 1)) - 1
    return 0, (1 << dtype.bits) - 1


def result_outside(low: int, high: int) -> str:
    """The reason a result or a converted value lies outside the range `[low, high]` of its type."""
    return f"the result is outside [{low}, {high}]"


def precision(number: int) -> int:
    """The bits a float needs to hold `number` exactly: its magnitude without trailing zeros."""
    magnitude = abs(number)
    return (magnitude >> ((magnitude & -magnitude).bit_length() - 1)).bit_length() if magnitude else 0


def has_invalid_lane(operand: Expr, whole: frozenset[str] = frozenset()) -> bool:
    """Whether a tile operand can hold an invalid lane, so that a reduction over it can find an empty row.

    Every tile variable it reads is taken as masked, the conservative answer, but those `whole` names: variables
    assigned only values with no invalid lane."""
    return can_be_invalid(operand, frozenset(_tile_variables(operand)) - whole)


def _tile_variables(e: Expr) -> set[str]:
    own = {e.name} if isinstance(e, Var) and isinstance(e.type, TileType) else set()
    return own.union(*(_tile_variables(child) for child in children(e)))


class Checks:
    """The checks of one scalar or tile operation or conversion, whose operands are variables or constants, so each may
    be read more than once. The operation's type is `expr`'s: a tile of its shape gives tile conditions. `explicit` adds
    the overflow failures of `checked_*`, which plain operators do not have. `whole` names the tile variables that hold
    no invalid lane, so that a reduction over one has no empty row."""

    def __init__(self, expr: Expr, *, explicit: bool = False, whole: frozenset[str] = frozenset()) -> None:
        self.expr = expr
        self.span = expr.span
        self.explicit = explicit
        self.whole = whole

    def conditions(self) -> tuple[Check, ...]:
        match self.expr:
            case Truncate() | Bitcast():
                return ()
            case Binary(op=op, lhs=a, rhs=b) if self.integer():
                return self.binary(op, a, b)
            case Unary(op=Op.NEG, operand=a) if self.signed and self.explicit:
                return (Check(self.equal(a, self.low), OverflowError, f"{self.dtype} negation overflows"),)
            case Cast(operand=x):
                return self.convert(x)
            case Reduce(op=Reduction.COUNT, serves=Serves.MEAN) as count if has_invalid_lane(count.operand, self.whole):
                return (Check(self.equal(count, 0), ZeroDivisionError, EMPTY_MEAN),)
            case Reduce(op=Reduction.MAX | Reduction.MIN) as extreme if has_invalid_lane(extreme.operand, self.whole):
                count = Reduce(
                    self.typed(I32),
                    Reduction.COUNT,
                    extreme.operand,
                    extreme.axis,
                    extreme.keepdims,
                    acc=I32,
                    span=self.span,
                )
                return (
                    Check(self.equal(count, 0), ZeroDivisionError, f"{extreme.op} over a row with no valid element"),
                )
        return ()

    def normalizing(self, name: str) -> tuple[Check, ...]:
        """The failures of `self.expr`, the row maximum of the normalizing reduction `name`: a NaN makes the shift NaN,
        a +inf makes `inf - inf` execute, and a -inf means every score is masked, so the normalizer is an empty sum."""
        top = self.expr
        return (
            Check(self.compare(Op.NE, top, top), ValueError, f"{name} over a row with a NaN score"),
            Check(
                self.compare(Op.EQ, top, Const(top.dtype, math.inf, span=self.span)),
                ValueError,
                f"{name} over a row with a +inf score: inf - inf is NaN",
            ),
            Check(
                self.compare(Op.EQ, top, Const(top.dtype, -math.inf, span=self.span)),
                ZeroDivisionError,
                f"{name} over a row whose every score is -inf",
            ),
        )

    def binary(self, op: Op, a: Expr, b: Expr) -> tuple[Check, ...]:
        match op:
            case Op.DIV:
                return self.divide(a, b)
            case Op.MOD if not isinstance(b, Const) or b.value == 0:  # a nonzero constant divisor never fails
                return (Check(self.equal(b, 0), ZeroDivisionError, DIVISION_BY_ZERO),)
            case Op.MOD:
                return ()
        if not self.explicit:
            return ()
        match op:
            case Op.ADD:
                return self.add(a, b)
            case Op.SUB:
                return self.subtract(a, b)
            case Op.MUL:
                return self.multiply(a, b)
            case Op.SHL:
                return self.shift(a, b)
        return ()

    def add(self, a: Expr, b: Expr) -> tuple[Check, ...]:
        message = f"{self.dtype} addition overflows"
        if not self.machine_width:
            return (Check(self.outside(self.widened(Op.ADD, a, b)), OverflowError, message),)
        total = self.bitwise(Op.WADD, a, b)
        if not self.signed:
            return (Check(self.compare(Op.LT, total, a), OverflowError, message),)
        sign = self.bitwise(Op.AND, self.bitwise(Op.XOR, a, total), self.bitwise(Op.XOR, b, total))
        return (Check(self.negative(sign), OverflowError, message),)

    def subtract(self, a: Expr, b: Expr) -> tuple[Check, ...]:
        message = f"{self.dtype} subtraction overflows"
        if not self.signed:
            return (Check(self.compare(Op.LT, a, b), OverflowError, message),)
        if not self.machine_width:
            return (Check(self.outside(self.widened(Op.SUB, a, b)), OverflowError, message),)
        total = self.bitwise(Op.WSUB, a, b)
        sign = self.bitwise(Op.AND, self.bitwise(Op.XOR, a, b), self.bitwise(Op.XOR, a, total))
        return (Check(self.negative(sign), OverflowError, message),)

    def multiply(self, a: Expr, b: Expr) -> tuple[Check, ...]:
        message = f"{self.dtype} multiplication overflows"
        if not self.machine_width:
            return (Check(self.outside(self.widened(Op.MUL, a, b)), OverflowError, message),)
        return (Check(self.compare(Op.MUL_OVERFLOWS, a, b), OverflowError, message),)  # the multiply's overflow flag

    def divide(self, a: Expr, b: Expr) -> tuple[Check, ...]:
        """A division fails on a zero divisor, and a signed one on the lowest value over -1. A constant divisor
        decides both when the kernel is captured, so it takes no check that could never fire: one fewer failure state,
        and a launch with none needs no error buffer."""
        constant = b.value if isinstance(b, Const) else None
        checks = [] if constant not in (None, 0) else [Check(self.equal(b, 0), ZeroDivisionError, DIVISION_BY_ZERO)]
        if self.signed and constant in (None, -1):
            minimum = self.compare(Op.LAND, self.equal(a, self.low), self.equal(b, -1))
            checks.append(Check(minimum, OverflowError, f"{self.dtype} division overflows"))
        return tuple(checks)

    def shift(self, a: Expr, b: Expr) -> tuple[Check, ...]:
        """A left shift fails when its count is the width or more, read as an unsigned value, so a negative count fails
        too, or when a set bit leaves the type. A count of a Python int reads as the i64 it is."""
        unsigned = self.typed(uint(64), b.shape)
        count = Cast(unsigned, b, span=self.span)
        width = Const(uint(64), self.bits, span=self.span)
        too_wide = self.compare(Op.LAND, self.compare(Op.GE, count, width), self.compare(Op.NE, a, self.zero))
        escapes = self.compare(Op.GT, a, self.shifted(self.high, b))
        if self.signed:
            escapes = self.compare(Op.LOR, self.compare(Op.LT, a, self.shifted(self.low, b)), escapes)
        overflow = self.compare(Op.LAND, self.compare(Op.NE, a, self.zero), escapes)
        return (
            Check(too_wide, OverflowError, f"{self.dtype} left shift by the width or more overflows"),
            Check(overflow, OverflowError, f"{self.dtype} left shift overflows"),
        )

    def convert(self, x: Expr) -> tuple[Check, ...]:
        """A float conversion into an integer, which always fails when it is NaN or out of range. An integer conversion
        that narrows the range fails only in the explicit form: `.to` keeps the low bits."""
        if not self.integer():
            return ()
        if x.dtype.kind is Kind.FLOAT:
            return self.from_float(x)
        if self.explicit and (x.dtype.kind in INTEGER or x.dtype == PY_INT):
            return self.narrowing(x)
        return ()

    def narrowing(self, x: Expr) -> tuple[Check, ...]:
        """A Python int is an i64, the width a launch's integers have, so it narrows like one."""
        source = I64 if x.dtype == PY_INT else x.dtype
        (low, high), (source_low, source_high) = limits(self.dtype), limits(source)
        out: list[Expr] = []
        if low > source_low:
            out.append(self.compare(Op.LT, x, Const(source, low, span=self.span)))
        if high < source_high:
            out.append(self.compare(Op.GT, x, Const(source, high, span=self.span)))
        if not out:
            return ()
        return (Check(reduce(lambda a, b: self.compare(Op.LOR, a, b), out), OverflowError, self.out_of_range()),)

    def from_float(self, x: Expr) -> tuple[Check, ...]:
        """A float truncates toward zero, so it is in range when it lies above low - 1 and below high + 1. Each bound is
        compared in the float type it is exact in: a bound the type cannot hold is the first value past it."""
        probe = x if x.dtype in (F32, F64) else Cast(self.typed(F32, x.shape), x, span=self.span)
        low, high = limits(self.dtype)
        nan = Check(self.compare(Op.NE, probe, probe), ValueError, NOT_A_NUMBER)
        above = self.compare(Op.GE, probe, Const(probe.dtype, float(high + 1), span=self.span))
        if precision(low - 1) <= probe.dtype.man + 1:
            below = self.compare(Op.LE, probe, Const(probe.dtype, float(low - 1), span=self.span))
        else:
            below = self.compare(Op.LT, probe, Const(probe.dtype, float(low), span=self.span))
        return (nan, Check(self.compare(Op.LOR, below, above), OverflowError, self.out_of_range()))

    def out_of_range(self) -> str:
        return f"conversion to {self.dtype} does not fit"

    def outside(self, total: Expr) -> Expr:
        """Whether a 64-bit result of sub-byte operands leaves the range of the dtype."""
        above = self.compare(Op.GT, total, Const(total.dtype, self.high, span=self.span))
        if not self.signed:
            return above
        return self.compare(Op.LOR, self.compare(Op.LT, total, Const(total.dtype, self.low, span=self.span)), above)

    def widened(self, op: Op, a: Expr, b: Expr) -> Binary:
        """The operation in 64 bits, for a sub-byte integer: its word holds more bits than its type, so the wrapped
        result of the word does not show an overflow of the type."""
        wide = sint(64) if self.signed else uint(64)
        return Binary(
            self.typed(wide),
            op,
            Cast(self.typed(wide, a.shape), a, span=self.span),
            Cast(self.typed(wide, b.shape), b, span=self.span),
            span=self.span,
        )

    def shifted(self, number: int, count: Expr) -> Binary:
        return Binary(self.typed(self.dtype), Op.SHR, self.constant(number), count, span=self.span)

    def negative(self, value: Expr) -> Binary:
        return self.compare(Op.LT, value, self.zero)

    def bitwise(self, op: Op, a: Expr, b: Expr) -> Binary:
        return Binary(self.typed(self.dtype), op, a, b, span=self.span)

    def equal(self, a: Expr, number: int) -> Binary:
        return self.compare(Op.EQ, a, Const(a.dtype, number, span=self.span))

    def compare(self, op: Op, a: Expr, b: Expr) -> Binary:
        return Binary(self.typed(U1), op, a, b, span=self.span)

    def typed(self, dtype: Dtype, shape: tuple[int, ...] | None = None) -> Dtype | TileType:
        """`dtype` as the type of a value of `shape`, which defaults to the shape of the operation: a tile, or
        the scalar."""
        shape = self.expr.shape if shape is None else shape
        return TileType(dtype, shape) if shape else dtype

    @property
    def dtype(self) -> Dtype:
        """The type the operation computes in: a Python int computes as the i64 a launch's integers are, and is checked
        as one."""
        return I64 if self.expr.dtype == PY_INT else self.expr.dtype

    @property
    def bits(self) -> int:
        return self.dtype.bits

    @property
    def machine_width(self) -> bool:
        """Whether the type fills an integer word of the machine, so a wrapped result of the type itself shows its
        overflow and nothing is computed in a wider word."""
        return self.bits in (8, 16, 32, 64)

    @property
    def signed(self) -> bool:
        return self.dtype.kind is Kind.SINT

    @property
    def low(self) -> int:
        return limits(self.dtype)[0]

    @property
    def high(self) -> int:
        return limits(self.dtype)[1]

    @property
    def zero(self) -> Const:
        return self.constant(0)

    def integer(self) -> bool:
        return self.dtype.kind in INTEGER

    def constant(self, number: int) -> Const:
        return Const(self.dtype, number, span=self.span)
