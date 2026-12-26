import ast
import math
import operator
import sys
from abc import abstractmethod
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from ...errors import Span
from ..blocks import KRN_PACKAGE
from ..dtypes import COMPLEX, F32, PY_COMPLEX, PY_FLOAT, PY_INT, U1, Dtype, Kind, complex_of, denominator_of, part_of
from ..ir import Atomic, Const, Expr, Fn, Math, Op, TileType, Unary, ValueType
from ..source import Module
from ..syntax import call_to, located, name_read
from ..validity import children
from .scope import Scope, retype
from .values import Binding, Consumer, Lowered, StructVal, TypeVal

COMPLEX_FOLDS: dict[Op, Callable[[complex, complex], complex]] = {
    Op.ADD: operator.add,
    Op.SUB: operator.sub,
    Op.MUL: operator.mul,
    Op.DIV: operator.truediv,
}


RATIONAL_FILE = KRN_PACKAGE / "math" / "rational_rows.py"


DYADIC_FILE = KRN_PACKAGE / "math" / "core" / "_dyadic.py"


REDUCED_FILES = frozenset({RATIONAL_FILE, DYADIC_FILE})


RATIONAL_ROWS = {Op.ADD: "total", Op.SUB: "difference", Op.MUL: "product", Op.DIV: "quotient"}


RATIONAL_ORDER = {
    Op.LT: ("less", False, False),
    Op.GT: ("less", True, False),
    Op.LE: ("less", True, True),
    Op.GE: ("less", False, True),
    Op.EQ: ("equal", False, False),
    Op.NE: ("equal", False, True),
}


RATIONAL_TAKES = "they take + - * /, unary - and the comparisons"


COMPLEX_TAKES = "they take + - * /, unary -, == and !=, and have no order"


def shaped(dtype: Dtype, shape: tuple[int, ...] | None) -> Dtype | TileType:
    """A tile of `shape`, or a scalar where there is none."""
    return dtype if shape is None else TileType(dtype, shape)


class Composites(Scope):
    """The arithmetic of complex values and of fractions, each a value of two parts."""

    @abstractmethod
    def binary(self, op: Op, lhs: Expr, rhs: Expr, node: ast.AST) -> Expr: ...

    @abstractmethod
    def inline(
        self,
        module: Module,
        fn: ast.FunctionDef,
        node: ast.Call,
        owner: StructVal | None,
        consumer: Consumer | None = None,
        enclosing: Mapping[str, Binding] | None = None,
        lower: Callable[[list[Binding | None]], Lowered] | None = None,
    ) -> Binding | None: ...

    def check_broadcast_effects(
        self, operands: Sequence[Expr], shape: tuple[int, ...] | None, node: ast.AST | Span
    ) -> None:
        def atomic(expression: Expr) -> bool:
            return isinstance(expression, Atomic) or any(atomic(child) for child in children(expression))

        if shape is not None and any(not operand.shape and atomic(operand) for operand in operands):
            raise self.error(
                node,
                "bind scalar atomic results to local variables before broadcasting over a tile; "
                "the scalar emitter would otherwise repeat the atomic for each lane",
            )

    def complex_operands(self, op: Op, lhs: Expr, rhs: Expr, node: ast.AST) -> tuple[Expr, Expr]:
        """The operands of `+ - * /` as two values of one complex type."""
        if op not in COMPLEX_FOLDS:
            raise self.error(node, f"`{op}` is not defined for complex values: {COMPLEX_TAKES}")
        first, second = self.complex_pair(lhs, rhs, node)
        if not first.dtype.arithmetic:
            raise self.stored_only(str(op), first.dtype, node)
        return first, second

    def complex_equality(self, op: Op, lhs: Expr, rhs: Expr, node: ast.AST) -> Expr:
        """`lhs == rhs` or `lhs != rhs` of complex values, from their parts, as NumPy compares them."""
        a, b = self.literal_value(lhs), self.literal_value(rhs)
        if a is not None and b is not None:
            exact = [side.value if isinstance(side, Const) else value for side, value in ((lhs, a), (rhs, b))]
            return Const(U1, (exact[0] == exact[1]) == (op is Op.EQ), span=self.module.span(node))
        first, second = (self.temporary(value) for value in self.complex_pair(lhs, rhs, node))
        real, imag = (
            self.binary(op, self.complex_math(fn, first, node), self.complex_math(fn, second, node), node)
            for fn in (Fn.REAL, Fn.IMAG)
        )
        return self.binary(Op.LAND if op is Op.EQ else Op.LOR, real, imag, node)

    def complex_pair(self, lhs: Expr, rhs: Expr, node: ast.AST) -> tuple[Expr, Expr]:
        """2 operands, one of them complex, as two values of one complex type."""
        left, right = lhs.dtype, rhs.dtype
        dtype = self.complex_type(left, right, node)
        first, second = self.lifted_complex(lhs, dtype, node), self.lifted_complex(rhs, dtype, node)
        if first is None or second is None:
            part = part_of(dtype)
            raise self.error(
                node,
                f"complex arithmetic takes values of one complex type, its {part} parts or Python numbers, got "
                f"{left} and {right}: convert the other operand with .to({part})",
            )
        return first, second

    def complex_type(self, left: Dtype, right: Dtype, node: ast.AST) -> Dtype:
        """The complex type 2 operands compute in."""
        typed = next((dtype for dtype in (left, right) if dtype.is_complex and dtype != PY_COMPLEX), None)
        if typed is not None:
            return typed
        real = right if left == PY_COMPLEX else left
        if complex_of(real) not in COMPLEX:
            raise self.error(
                node, f"a complex literal beside a {real} value has no complex type: convert it to a float"
            )
        return complex_of(real)

    def lifted_complex(self, value: Expr, dtype: Dtype, node: ast.AST | Span) -> Expr | None:
        """`value` as the complex type `dtype`, or None where that type does not take it."""
        own = value.dtype
        if own == dtype:
            return value
        if own == PY_COMPLEX and isinstance(value, Math):
            return self.complex_of_parts(dtype, value.args[0], value.args[1], node)
        if own == part_of(dtype) or (isinstance(value, Const) and own.is_py):
            return self.complex_of_parts(dtype, value, Const(PY_FLOAT, 0.0, span=self.site(node)), node)
        return None

    def folded_complex(self, op: Op, lhs: Expr, rhs: Expr, node: ast.AST) -> Expr | None:
        """`lhs op rhs` of 2 untyped literals, folded as Python does, or None where an operand is typed."""
        a, b = self.literal_value(lhs), self.literal_value(rhs)
        if a is None or b is None:
            return None
        if op not in COMPLEX_FOLDS:
            raise self.error(node, f"`{op}` is not defined for complex values: {COMPLEX_TAKES}")
        try:
            return self.complex_literal(COMPLEX_FOLDS[op](a, b), self.module.span(node))
        except ZeroDivisionError:
            raise self.error(node, "a complex literal is divided by zero") from None

    @staticmethod
    def complex_literal(value: complex, span: Span) -> Math:
        """A Python complex literal: its 2 parts as Python floats, until an operand gives it a type."""
        parts = (Const(PY_FLOAT, value.real, span=span), Const(PY_FLOAT, value.imag, span=span))
        return Math(PY_COMPLEX, Fn.COMPLEX, parts, span=span)

    @staticmethod
    def literal_value(e: Expr) -> complex | None:
        """The number an untyped literal holds, as a Python complex, or None for a typed value."""
        match e:
            case Math(type=Dtype() as dtype, args=(Const(value=real), Const(value=imag))) if dtype == PY_COMPLEX:
                return complex(real, imag)
            case Const(dtype=dtype, value=value) if dtype in (PY_INT, PY_FLOAT):
                if abs(value) <= sys.float_info.max:
                    return complex(value)
                return complex(math.inf if value > 0 else -math.inf)
        return None

    def complex_from_parts(self, dtype: Dtype, node: ast.Call) -> Expr:
        """`c64(real, imag)`: a complex value of two parts of its component type, which literals adopt."""
        args = self.arguments(node, ("real", "imag"))
        part = part_of(dtype)
        parts = [self.expr(args[name]) for name in ("real", "imag")]
        for value in parts:
            if not (isinstance(value, Const) and value.dtype.is_py) and value.dtype != part:
                raise self.error(
                    node, f"`{ast.unparse(node.func)}` takes two {part} parts, got {value.dtype}: use .to({part})"
                )
        return self.complex_of_parts(dtype, parts[0], parts[1], node)

    def complex_conversion(self, dtype: Dtype, e: Expr, node: ast.AST) -> Expr:
        """An explicit conversion to a complex type."""
        source = e.dtype
        if not dtype.is_complex:
            raise self.error(
                node, f"a {source} value does not convert to {dtype}: take its `.real`, its `.imag` or `abs`"
            )
        part = part_of(dtype)
        if not source.is_complex:
            zero = Const(PY_FLOAT, 0.0, span=self.module.span(node))
            return self.complex_of_parts(dtype, self.convert(part, e, node), zero, node)
        real, imag = (self.convert(part, self.complex_math(fn, e, node), node) for fn in (Fn.REAL, Fn.IMAG))
        return self.complex_of_parts(dtype, real, imag, node)

    def complex_of_parts(self, dtype: Dtype, real: Expr, imag: Expr, node: ast.AST | Span) -> Expr:
        """The complex value of `dtype` whose parts are `real` and `imag`."""
        real, imag = (self.coerce(value, part_of(dtype), node) for value in (real, imag))
        shape = self.broadcast(real.type, imag.type, node)
        self.check_broadcast_effects((real, imag), shape, node)
        return Math(shaped(dtype, shape), Fn.COMPLEX, (real, imag), span=self.site(node))

    def complex_math(self, fn: Fn, value: Expr, node: ast.AST) -> Expr:
        """A part or the modulus of a complex value, as floats of the component type, or its conjugate."""
        dtype = value.dtype if fn is Fn.CONJ else part_of(value.dtype)
        return Math(retype(value.type, dtype), fn, (value,), span=self.module.span(node))

    def complex_value(self, node: ast.expr, kind: Kind = Kind.COMPLEX) -> Expr | None:
        """The complex value an expression of the kernel is, or the fraction for `Kind.RATIONAL`, else None.

        A name that is not a local of the kernel is left to its own refusal, so that `np` keeps its message."""
        local = isinstance(node, ast.Name) and node.id in self.env
        if not (local or isinstance(node, (ast.Subscript, ast.BinOp, ast.UnaryOp))):
            return None
        value = self.binding(node)
        return value if isinstance(value, Expr) and value.dtype.kind is kind else None

    def floated(self, value: Expr, other: Expr, node: ast.AST) -> Expr:
        """`value` converted to a float where it is a fixed-width integer meeting one, as in C.

        The index of a loop is a plain number, and one that meets a plain float gives an f32."""
        mine, theirs = value.dtype, other.dtype
        if mine == PY_INT and theirs == PY_FLOAT and self.counts_passes(value):
            return self.convert(F32, value, node)
        if not mine.is_int or mine == U1 or not (theirs.is_float or theirs == PY_FLOAT):
            return value
        return self.convert(theirs if theirs.is_float else F32, value, node)

    def broadcast(self, a: ValueType, b: ValueType, node: ast.AST | Span) -> tuple[int, ...] | None:
        """numpy broadcasting of tile shapes, aligned from the right; None when both are scalars."""
        shapes = [t.shape for t in (a, b) if isinstance(t, TileType)]
        if not shapes:
            return None
        width = max(len(s) for s in shapes)
        padded = [(1,) * (width - len(s)) + s for s in shapes]
        merged = tuple(max(dims) for dims in zip(*padded, strict=True))
        if any(d not in (1, m) for dims, m in zip(zip(*padded, strict=True), merged, strict=True) for d in dims):
            raise self.error(node, f"tile shapes {shapes[0]} and {shapes[-1]} do not broadcast")
        return merged

    def call_row(self, file: Path, name: str, args: Sequence[Expr | TypeVal | ast.expr], node: ast.AST) -> Expr:
        """Call the kernel `name` of a file of rows that the compiler itself calls."""
        module = Module.read(file)
        function = module.defs.get(name)
        if not isinstance(function, ast.FunctionDef):
            raise self.error(node, f"`{name}` has no kernel in `{file.stem}` to inline")
        bound: dict[str, Binding] = {self.fresh("row"): arg for arg in args if not isinstance(arg, ast.expr)}
        names = iter(bound)
        written = [arg if isinstance(arg, ast.expr) else name_read(next(names)) for arg in args]
        with self.bindings(bound):
            call = located(call_to(name, *written), node)
            return self.require_expr(self.inline(module, function, call, None), node)

    def rational_from_parts(self, dtype: Dtype, node: ast.Call) -> Expr:
        """`q64(num, den)`: the fraction of two integers, in lowest terms with its sign on the numerator."""
        args = self.arguments(node, ("num", "den"))
        num, den = (self.expr(args[name]) for name in ("num", "den"))
        unsigned = den.dtype == denominator_of(dtype)
        written = self.complex_of_parts(dtype, num, self.convert(part_of(dtype), den, node) if unsigned else den, node)
        if self.module.path.resolve() in REDUCED_FILES:
            return written
        return self.call_row(RATIONAL_FILE, "reduced" if unsigned else "lowest", [written], node)

    def lifted_rational(self, value: Expr, dtype: Dtype, node: ast.AST) -> Expr:
        """`value` as the rational type `dtype`; an integer of its parts, or a Python one, is itself over 1."""
        own, part = value.dtype, part_of(dtype)
        if own == dtype:
            return value
        if own == part or (isinstance(value, Const) and own == PY_INT):
            return self.complex_of_parts(dtype, value, Const(PY_INT, 1, span=self.site(node)), node)
        raise self.error(
            node,
            f"fraction arithmetic takes values of one rational type, its {part} parts or Python integers, got {own}: "
            f"convert the operand with .to({dtype})",
        )

    def rational_binary(self, op: Op, lhs: Expr, rhs: Expr, node: ast.AST) -> Expr:
        """`lhs op rhs` where an operand is a fraction, by the row of `rational_rows` for the operator."""
        dtype = next(found for found in (lhs.dtype, rhs.dtype) if found.is_rational)
        first, second = (self.lifted_rational(value, dtype, node) for value in (lhs, rhs))
        if op in RATIONAL_ROWS:
            return self.call_row(RATIONAL_FILE, RATIONAL_ROWS[op], [first, second], node)
        if op not in RATIONAL_ORDER:
            raise self.error(node, f"`{op}` is not defined for fractions: {RATIONAL_TAKES}")
        row, swapped, negated = RATIONAL_ORDER[op]
        answer = self.call_row(RATIONAL_FILE, row, [second, first] if swapped else [first, second], node)
        return Unary(answer.type, Op.NOT, answer, span=self.module.span(node)) if negated else answer

    def rational_conversion(self, dtype: Dtype, e: Expr, node: ast.AST) -> Expr:
        """An explicit conversion to or from a fraction."""
        source = e.dtype
        if dtype.is_rational and (source.is_int or source == PY_INT):
            one = Const(PY_INT, 1, span=self.site(node))
            return self.complex_of_parts(dtype, self.convert(part_of(dtype), e, node), one, node)
        wanted = part_of(dtype) if dtype.is_rational else dtype
        if not source.is_rational or not (dtype.is_rational or (dtype.is_float and dtype.arithmetic)):
            raise self.error(
                node,
                f"a {source} value does not convert to {dtype}: a fraction converts to a float or to a fraction of "
                "another width, and an integer to a fraction",
            )
        held = self.temporary(e)
        num = self.convert(wanted, self.complex_math(Fn.REAL, held, node), node)
        under = self.convert(denominator_of(source), self.complex_math(Fn.IMAG, held, node), node)
        if dtype.is_rational:
            den = self.convert(wanted, self.convert(denominator_of(dtype), under, node), node)
            return self.complex_of_parts(dtype, num, den, node)
        return self.binary(Op.DIV, num, self.convert(dtype, under, node), node)
