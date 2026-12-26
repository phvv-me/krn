import ast
import math
from abc import abstractmethod
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from types import FunctionType, UnionType
from typing import get_args, get_origin

from ..._internals import operation_source
from ..._internals.math_constant import MathConstant
from ..._internals.records import Message
from ...errors import (
    CaptureError,
    ConstantOverflowError,
    ConstantShiftError,
    ConstantValueError,
    ConstantZeroDivisionError,
    Span,
)
from ...facts.targets import Feature
from ...frontend.memory import Space
from ...types.numbers.floating import widens_to
from .. import narrow as narrow_floats
from ..binding import parameters
from ..blocks import KRN_PACKAGE
from ..checks import Check, Checks
from ..dtypes import (
    BF16,
    C64,
    F32,
    F64,
    FLOAT_OF,
    I32,
    I64,
    PY_COMPLEX,
    PY_FLOAT,
    PY_INT,
    Q64,
    U1,
    U8,
    U32,
    Arithmetic,
    Dtype,
    Kind,
    Sketch,
    from_sketch,
    is_sketch_type,
    part_of,
    to_sketch,
)
from ..exceptions import NeedsConstant
from ..guarded import Guarded
from ..ir import (
    Assign,
    Binary,
    Bitcast,
    Cast,
    Const,
    Dim,
    Expr,
    Fill,
    If,
    Intrinsic,
    Op,
    Select,
    SliceExpr,
    Stmt,
    TensorRef,
    TensorType,
    TileType,
    Truncate,
    Unary,
    Var,
)
from ..narrow import is_narrow
from ..numerics import float64_refusal
from ..source import Module, slice_args
from ..space import BINARY, joins, joins_value
from ..syntax import call_to, located
from ..validity import children
from .composites import RATIONAL_FILE, Composites, shaped
from .scope import COMPARISONS, retype
from .values import Auto, Binding, FunctionVal, Number, OperationVal, TypeVal

INTEGERS = frozenset({Kind.UINT, Kind.SINT, Kind.PY_INT})


ROUNDED_FILE = KRN_PACKAGE / "math" / "rounded_conversions.py"


BINOPS: dict[type[ast.operator], Op] = {
    ast.Add: Op.ADD,
    ast.Sub: Op.SUB,
    ast.Mult: Op.MUL,
    ast.Div: Op.DIV,
    ast.FloorDiv: Op.DIV,
    ast.Mod: Op.MOD,
    ast.BitAnd: Op.AND,
    ast.BitOr: Op.OR,
    ast.BitXor: Op.XOR,
    ast.LShift: Op.SHL,
    ast.RShift: Op.SHR,
}


FOLDS: Mapping[Op, Callable[..., float | bool]] = {
    **BINARY,
    Op.DIV: lambda a, b: a // b if isinstance(a, int) and isinstance(b, int) else a / b,
    Op.LAND: lambda a, b: bool(a and b),
    Op.LOR: lambda a, b: bool(a or b),
}


INTEGER_ONLY = {Op.AND, Op.OR, Op.XOR, Op.SHL, Op.SHR, Op.MOD}


FLOAT_STEPS = {Op.ADD, Op.SUB, Op.MUL, Op.DIV}


MIRRORED = {Op.LT: Op.GT, Op.GT: Op.LT, Op.LE: Op.GE, Op.GE: Op.LE, Op.EQ: Op.EQ, Op.NE: Op.NE}


WIDENING = Arithmetic.LOSSLESS


def stores_as(found: Dtype, dtype: Dtype) -> bool:
    """Whether a store of a `found` value into a `dtype` tensor converts it by itself.
    A store converts as a C assignment does: any number into a float, and an integer into a wider one."""
    floats = dtype.is_float and (found.is_float or found.is_int)
    integers = dtype.is_int and found.is_int and widens_to(to_sketch(found), to_sketch(dtype))
    return found != dtype and (floats or integers)


def union_members(annotation: ast.expr) -> list[ast.expr]:
    """The members of an annotation written as a union, or as constraints `(c64, c128)`, else itself."""
    if isinstance(annotation, ast.BinOp) and isinstance(annotation.op, ast.BitOr):
        return [*union_members(annotation.left), *union_members(annotation.right)]
    return list(annotation.elts) if isinstance(annotation, ast.Tuple) else [annotation]


def bound_classes(module: Module, members: Sequence[ast.expr]) -> list[Sketch | None]:
    """The classes that the members of a type parameter's bound name, a union flattened into its members."""
    resolved = [module.sketch(member) for member in members]
    return [cls for bound in resolved for cls in (get_args(bound) if isinstance(bound, UnionType) else (bound,))]


def _wrap(dtype: Dtype, value: Number) -> Number:
    """The low bits of `value` in `dtype`: a packed word's lanes wrap, and floats stay floats."""
    if dtype.is_float:
        return float(value)
    bits = int(value) & ((1 << dtype.bits) - 1)
    return bits - (1 << dtype.bits) if dtype.kind is Kind.SINT and bits >> (dtype.bits - 1) else bits


def zero_const(dtype: Dtype, span: Span) -> Const:
    """The zero of an element type: 0.0 for a float, 0 otherwise."""
    return Const(dtype, 0.0 if dtype.is_float else 0, span=span)


def convert_constant(dtype: Dtype, value: Number, span: Span) -> Number:
    """An explicit conversion of a constant, which must fit; a float is cut toward zero as at run time."""
    if dtype.kind is not Kind.PY_INT and not dtype.is_int:
        return _wrap(dtype, value)
    if isinstance(value, float) and math.isnan(value):
        raise ConstantValueError(span, "NaN has no integer value")
    if isinstance(value, float) and math.isinf(value):
        raise ConstantOverflowError(span, "infinity has no integer value")
    if dtype.kind is Kind.PY_INT:
        return int(value)
    if not dtype.fits(integer := int(value)):
        raise ConstantOverflowError(span, f"constant {value} does not fit {dtype}")
    return integer


def head_name(annotation: ast.expr | None) -> ast.expr | None:
    """`tuple` in the annotation `tuple[F, F]`, `krn.Kernel` in `krn.Kernel[[F], F]`, and `F` in `F`."""
    return annotation.value if isinstance(annotation, ast.Subscript) else annotation


def annotation_head(annotation: ast.expr | None) -> str | None:
    """The last name of an annotation's head, as `Kernel` in `krn.Kernel[[F], F]`."""
    match head_name(annotation):
        case ast.Name(id=name) | ast.Attribute(attr=name):
            return name
    return None


def _typed_by_language(e: Expr) -> bool:
    """Whether the language alone gives `e` its type, whatever the kernel is called with.

    A thread, block or grid index, a count, an extent, and arithmetic over those alone are. A value read from an
    argument or a local is not, since another call may give it another type, and neither is a constant: one folded
    from an integer argument reads as a literal does, and that argument may be a wider variable in another call."""
    match e:
        case Intrinsic(args=()) | Dim():
            return True
        case Unary() | Binary() | Select() | Cast():
            return all(_typed_by_language(child) for child in children(e))
    return False


class Operators(Composites):
    """The operators and conversions of numbers and tiles, with the check that each one needs."""

    @abstractmethod
    def accumulator(self, dtype: Dtype, node: ast.AST) -> Dtype: ...

    @abstractmethod
    def operation_call(self, function: FunctionType, call: ast.Call) -> Expr: ...

    def truth(self, node: ast.expr) -> Expr:
        """The test of an `if`, a conditional expression or a `while`: a u1 value or a nonzero number.

        `and` and `or` stay with `mask`, since Python's give an operand, not a bool."""
        if isinstance(node, ast.BoolOp):
            return self.mask(node)
        value = self.expr(node)
        dtype = value.dtype
        if dtype == U1:
            return value
        if not (dtype.is_int or dtype.is_float or dtype in (PY_INT, PY_FLOAT)):
            raise self.error(node, f"condition must be u1 or a number, got {value.type}: `{ast.unparse(node)}`")
        return self.binary(Op.NE, value, Const(dtype, 0, span=self.module.span(node)), node)

    def condition(self, node: ast.expr, written: ast.expr | None = None) -> Expr:
        """The test of a statement, one scalar u1 for the whole block; a refusal shows `written` if given."""
        value = self.truth(node)
        if isinstance(value.type, TileType):
            raise self.error(
                node,
                f"a statement's condition takes one scalar u1, got a tile of u1: `{ast.unparse(written or node)}`; "
                "a branch runs "
                "once for the whole block, so select per element with where(mask, a, b)",
            )
        return value

    def typed(self, found: Sketch | None, node: ast.AST) -> TypeVal | None:
        """The number type of a `krn` value that is a type itself."""
        return TypeVal(from_sketch(found)) if is_sketch_type(found) else None

    def axis_extent(self, ref: TensorRef, axis: int, span: Span) -> Expr:
        """The extent of an axis: a shared or a returned array's own, or a `Dim` that the launch reads."""
        if ref.space is Space.SHARED:
            return Const(PY_INT, ref.extent, span=span)
        allocated = self.returned_shapes.get(ref.path[0]) if len(ref.path) == 1 else None
        return allocated[axis] if allocated else Dim(PY_INT, ref, axis, span=span)

    def widened_left(self, node: ast.BinOp, lhs: Binding | None, rhs: Binding | None) -> Binding | None:
        """The left operand captured again in the right operand's integer type where that type is wider.

        So `a * b + c` computes `a * b` as wide as `c`, just as `c + a * b` does. A left operand that calls a function
        is kept, since capturing it twice would emit its statements twice."""
        if not (isinstance(lhs, Expr) and isinstance(rhs, Expr)) or self.indexing:
            return lhs
        left, right = lhs.dtype, rhs.dtype
        if not (left.is_int and left.standard and right.is_int and right.standard) or left.kind is not right.kind:
            return lhs
        if right.bits <= left.bits or any(isinstance(n, ast.Call) for n in ast.walk(node.left)):
            return lhs
        saved, self.expected = self.expected, self.wider_expected(right)
        try:
            return self.binding(node.left)
        finally:
            self.expected = saved

    def wider_expected(self, dtype: Dtype) -> Dtype | None:
        """The integer type the right operand of an operation on a `dtype` value computes in.

        It is the wider of `dtype` and the type an enclosing operation expects, when both are standard integers of one
        signedness."""
        if not (dtype.is_int and dtype.standard) or self.indexing:
            return self.expected
        if self.expected is None or self.expected.kind is not dtype.kind:
            return dtype
        return dtype if dtype.bits > self.expected.bits else self.expected

    def expected_width(self, value: Expr) -> Expr:
        """`value` widened to the integer type its enclosing operation expects, when that type holds it.

        In `state + data[at] * PRIME`, the byte multiplies as wide as `state`."""
        dtype = value.dtype
        wide = self.expected
        if wide is None or self.indexing or not (dtype.is_int and dtype.standard) or dtype.kind is not wide.kind:
            return value
        return Cast(retype(value.type, wide), value, span=value.span) if wide.bits > dtype.bits else value

    def operate(self, op: type[ast.operator], lhs: Expr, rhs: Expr, node: ast.AST) -> Expr:
        lhs, rhs = self.expected_width(lhs), self.expected_width(rhs)
        if self.widening is not None:
            lhs, rhs = self.accumulated(lhs, node), self.accumulated(rhs, node)
        if op is ast.Pow:
            return self.power(lhs, rhs, node)
        if op is ast.Div and all(each.dtype.kind in INTEGERS for each in (lhs, rhs)):
            lhs = self.binary(Op.MUL, lhs, Const(PY_FLOAT, 1.0, span=self.module.span(node)), node)
        result = self.binary(BINOPS[op], lhs, rhs, node)
        dtype = result.dtype
        if op is ast.FloorDiv and not dtype.is_int and dtype != PY_INT:
            raise self.error(node, "`//` is for integers; use `/` for floats")
        return self.checked(result)

    def accumulated(self, value: Expr, node: ast.AST) -> Expr:
        """`value` inside a `+=` update, a float narrower than the accumulator widened to it exactly."""
        dtype = value.dtype
        if not dtype.is_float:
            return value
        wide = self.accumulator(dtype, node) if isinstance(self.widening, Auto) else self.widening
        return self.convert(wide, value, node) if isinstance(wide, Dtype) and wide.bits > dtype.bits else value

    def checked(self, result: Expr, explicit: bool = False) -> Expr:
        """The operation `result` after its failure checks, each a guard on the operands that it reads.

        So a failing lane raises before it computes or stores anything. A scalar check that the kernel's own statements
        rule out (`Guarded`) is not emitted."""
        held = result
        checks = Checks(result, explicit=explicit, whole=self.whole_tiles, opening=self.opening).conditions()
        if checks:
            held = self.held(result)
            guarded = Guarded(self.dominating(), self.filled)
            for check in Checks(held, explicit=explicit, whole=self.whole_tiles, opening=self.opening).conditions():
                if check.cond.shape or not guarded.impossible(check.cond):
                    self.out.append(self.failure(check, held.span))
        if isinstance(held, Cast) and held.dtype.is_int and (held.operand.dtype.is_int or held.operand.dtype == PY_INT):
            return Truncate(held.type, held.operand, span=held.span)
        return held

    def failure(self, check: Check, span: Span) -> Stmt:
        """An `if` that fails where `check` holds, or for a tile one masked raise by the lanes that fail."""
        if self.lane_guard is not None:
            check = replace(check, cond=self.conjunction(check.cond, self.lane_guard, span))
        if not check.cond.shape:
            return self.guard(check.cond, check.cls, span, check.message, generated=True)
        raised = self.raise_site(check.cls, span, [self.as_payload(check.message, span)], generated=True)
        return replace(raised, cond=check.cond)

    def checked_indices(self, ref: TensorRef, items: list[Expr], node: ast.AST) -> list[Expr]:
        """The indices of a scalar element access, each checked against its extent on the CPU before it."""
        if not self.target.loop_blocks or any(isinstance(index, SliceExpr) for index in items):
            return items
        span = self.module.span(node)
        name = self.shared_names.get(ref.path[0], ref.path[0]) if ref.space is Space.SHARED else ".".join(ref.path)
        checked = []
        for axis, index in enumerate(items):
            extent = self.axis_extent(ref, axis, span)
            if (
                (isinstance(index, Const) and ref.space is Space.SHARED)
                or self.owned_in_range(index, extent)
                or self.host_checked(ref, index)
            ):
                checked.append(index)
                continue
            held = self.temporary(index) if self.has_effect(index) else index
            wide = held if held.type == PY_INT or held.dtype.bits >= I64.bits else self.widened(held, I64)
            below = self.binary(Op.LT, wide, Const(PY_INT, 0, span=span), node)
            beyond = self.binary(Op.GE, wide, extent, node)
            cond = self.binary(Op.LOR, below, beyond, node)
            message = Message.of(
                f"index {{}} is out of bounds for axis {axis} of `{name}` with extent {{}}",
                [self.scalar_tag(held, span), self.scalar_tag(extent, span)],
            )
            self.out.append(self.failure(Check(cond, IndexError, (message, (held, extent))), span))
            checked.append(held)
        return checked

    def host_checked(self, ref: TensorRef, index: Expr) -> bool:
        """Whether the host proves `index` in range for an element of `ref` before every launch.

        It does for the item of an open `items` loop: the launch reads each such axis of a parameter
        (`space.item_indexes`) and refuses one shorter than the loop's count (`space.item_extent`)."""
        return (
            isinstance(index, Var)
            and index.name in self.owned
            and ref.space is Space.GLOBAL
            and ref.path[0] in self.entry_names
        )

    def power(self, base: Expr, exponent: Expr, node: ast.AST) -> Expr:
        """Integer powers are repeated multiplication, checked like `*`; other float powers use libm."""
        dtype, span = base.dtype, self.module.span(node)
        if isinstance(base, Const) and isinstance(exponent, Const) and dtype.is_py and exponent.dtype.is_py:
            value = base.value**exponent.value
            if isinstance(value, complex):
                raise self.error(node, "a constant power must be real; convert the base to T.f32 for IEEE NaN")
            folded = PY_INT if dtype == PY_INT and isinstance(exponent.value, int) and exponent.value >= 0 else PY_FLOAT
            return Const(folded, value, span=span)
        if isinstance(exponent, Const) and isinstance(exponent.value, int):
            n = exponent.value
            if n < 0 and (dtype.is_int or dtype == PY_INT):
                raise self.error(node, "negative integer powers return a Python float; convert the base to T.f32")
            if n >= 0 and (not dtype.is_float or n <= 8):
                if n == 0:
                    one = Const(dtype, 1.0 if dtype.is_float else 1, span=span)
                    return (
                        self.binary(Op.ADD, Fill(base.type, value=zero_const(base.dtype, span), span=span), one, node)
                        if isinstance(base.type, TileType)
                        else one
                    )
                if not isinstance(base.type, TileType):
                    base = self.temporary(base)
                result: Expr | None = None
                while n:
                    if n & 1:
                        result = base if result is None else self.operate(ast.Mult, result, base, node)
                    n >>= 1
                    if n:
                        base = self.operate(ast.Mult, base, base, node)
                assert result is not None
                return result
        if dtype.is_int or dtype == PY_INT:
            power = exponent.dtype
            if power.is_float or power == PY_FLOAT:
                return self.power(self.convert(power if power.is_float else F32, base, node), exponent, node)
            match node:
                case ast.BinOp(right=source) | ast.AugAssign(value=source) | ast.Call(args=[_, source]):
                    pass
                case _:
                    source = node
            raise self.needs_constant(source, exponent, "an integer exponent")
        if not isinstance(base.type, TileType) and not (base.dtype.is_float or base.dtype.kind is Kind.PY_FLOAT):
            raise self.error(node, f"`pow` is not defined for {base.type}")
        if base.dtype.is_py and exponent.dtype.is_py:
            base, exponent = self.convert(F32, base, node), self.convert(F32, exponent, node)
        call = call_to("pow", self.held_operand(base, node), self.held_operand(exponent, node))
        return self.operation_call(operation_source.named_function("krn.math.pow"), located(call, node))

    def visit_BoolOp(self, node: ast.BoolOp) -> Expr:
        op = Op.LAND if isinstance(node.op, ast.And) else Op.LOR
        value = self.mask(node.values[0])
        for operand in node.values[1:]:
            value = self._short_circuit(op, value, lambda operand=operand: self.mask(operand), node)
        return value

    def _short_circuit(self, op: Op, value: Expr, operand: Callable[[], Expr], node: ast.AST) -> Expr:
        """`value op operand`, where `operand` is captured only when `value` does not decide the result."""
        if isinstance(value, Const) and bool(value.value) == (op is Op.LOR):
            return value
        with self.collecting() as body:
            self.passed.append(value if op is Op.LAND else Unary(value.type, Op.NOT, value, span=value.span))
            right = operand()
            self.passed.pop()
        if not body or isinstance(value.type, TileType) or isinstance(right.type, TileType):
            self.out.extend(body)
            return self.binary(op, value, right, node)
        flag = self.declare(self.fresh("short_circuit"), U1, node)
        self.out.append(Assign(flag, value, span=self.module.span(node)))
        body.append(Assign(flag, right, span=self.module.span(node)))
        self.meanings[flag.name] = Binary(U1, op, value, right, span=self.module.span(node))
        self.closed.append(body)
        self.out.append(
            If(
                flag,
                tuple(body) if op is Op.LAND else (),
                tuple(body) if op is Op.LOR else (),
                span=self.module.span(node),
            )
        )
        return flag

    def visit_UnaryOp(self, node: ast.UnaryOp) -> Expr:
        operand, span = self.expr(node.operand), self.module.span(node)
        if isinstance(node.op, ast.USub):
            operand = self.numbered(Op.NEG, operand, operand, node)
        dtype = operand.dtype
        if dtype.kind is Kind.TOKEN:
            raise self.opaque_token("a unary operator", node)
        match node.op:
            case ast.Not() if dtype == U1:
                return (
                    Const(U1, not operand.value, span=span)
                    if isinstance(operand, Const)
                    else Unary(operand.type, Op.NOT, operand, span=span)
                )
            case ast.USub() if dtype in narrow_floats.FORMATS:
                return self.held_binary(Op.MUL, dtype, operand, Const(PY_FLOAT, -1.0, span=span), node)
            case ast.USub() if not dtype.arithmetic:
                raise self.stored_only("-", dtype, node)
            case ast.USub() if dtype.is_rational:
                return self.call_row(RATIONAL_FILE, "negative", [operand], node)
            case ast.USub() if dtype == PY_COMPLEX and (literal := self.literal_value(operand)) is not None:
                return self.complex_literal(-literal, span)
            case ast.USub() if dtype.is_float or dtype.is_py or dtype.is_complex or dtype.kind is Kind.SINT:
                if not isinstance(operand, Const):
                    return self.checked(Unary(operand.type, Op.NEG, operand, span=span))
                if dtype.kind is Kind.SINT and not dtype.fits(-operand.value):
                    raise self.error(node, f"constant -({operand.value}) does not fit {dtype}", ConstantOverflowError)
                return Const(dtype, -operand.value, span=span)
            case ast.Invert() if dtype.is_int:
                return Unary(operand.type, Op.INVERT, operand, span=span)
        raise self.error(node, f"unary `{type(node.op).__name__}` is not defined for {dtype}")

    def value_arm(self, node: ast.expr, side: Expr) -> Expr:
        """A branch of a runtime conditional, which must be a value, never a device function.

        A condition that reads entry ints is a `NeedsConstant`, so the launch keys them and the choice folds."""
        value = self.binding(node)
        if isinstance(value, FunctionVal | OperationVal):
            refusal = self.error(
                node,
                f"a runtime condition cannot select `{ast.unparse(node)}`, a device function: choose it with a "
                "capture-time constant, or branch with if/else and assign the function in each arm",
            )
            raise NeedsConstant(refusal, entries) if (entries := self.entry_params(side)) else refusal
        return self.require_expr(value, node)

    def visit_IfExp(self, node: ast.IfExp) -> Binding | None:
        cond = self.truth(node.test)
        if isinstance(cond, Const):
            return self.binding(node.body if cond.value else node.orelse)
        span = self.module.span(node)
        try:
            (then, then_body), (orelse, else_body) = self.arms(cond, node, span)
        except CaptureError as error:
            entries = () if isinstance(error, NeedsConstant) else self.entry_params(cond)
            raise (NeedsConstant(error, entries) if entries else error) from None
        self.refuse_joined_arms(then, orelse, then_body, else_body, node)
        if any(isinstance(e.type, TileType) for e in (cond, then, orelse)):
            self.out.extend((*then_body, *else_body))
            return self.where(cond, then, orelse, span)
        return self.branch_value(cond, then, then_body, orelse, else_body, node)

    def arms(self, cond: Expr, node: ast.IfExp, span: Span) -> tuple[tuple[Expr, list[Stmt]], tuple[Expr, list[Stmt]]]:
        """Each arm of a runtime conditional expression with its statements, the second under `not cond`."""
        return self.arm(cond, node.body, node), self.arm(Unary(cond.type, Op.NOT, cond, span=span), node.orelse, node)

    def refuse_joined_arms(
        self, then: Expr, orelse: Expr, then_body: list[Stmt], else_body: list[Stmt], node: ast.AST
    ) -> None:
        """Refuse an arm with a barrier, a collective or an arrival, which only its own threads reach."""
        joined = any(joins_value(e) for e in (then, orelse)) or joins((*then_body, *else_body))
        if joined or any(e.dtype.kind is Kind.TOKEN for e in (then, orelse)):
            raise self.error(
                node,
                "one arm of a conditional expression holds a barrier or a collective, which only its own threads "
                "reach: compute it before the conditional and select its result",
            )

    def branch_value(
        self, cond: Expr, then: Expr, then_body: list[Stmt], orelse: Expr, else_body: list[Stmt], node: ast.AST
    ) -> Expr:
        """A scalar conditional from its captured arms: a select, or an `if` around the statements they need."""
        then, orelse = self.counted(then, orelse), self.counted(orelse, then)
        then, orelse = self.floated(then, orelse, node), self.floated(orelse, then, node)
        dtype = self.arith.common(then.dtype, orelse.dtype)
        if dtype is None:
            raise self.error(node, f"branches of a conditional have types {then.type} and {orelse.type}")
        then, orelse = self.coerce(then, dtype, node), self.coerce(orelse, dtype, node)
        span = self.module.span(node)
        if not then_body and not else_body:
            return Select(dtype, cond, then, orelse, span=span)
        result = self.declare(self.fresh("conditional"), dtype, node)
        then_body.append(Assign(result, then, span=span))
        else_body.append(Assign(result, orelse, span=span))
        self.closed.extend((then_body, else_body))
        self.out.append(If(cond, tuple(then_body), tuple(else_body), span=span))
        return result

    def arm(self, side: Expr, node: ast.expr, site: ast.AST) -> tuple[Expr, list[Stmt]]:
        """The value and the statements of an arm, captured with the lanes that all sides around it admit."""
        with self.collecting() as body:
            outer, span = self.lane_guard, self.module.span(site)
            self.lane_guard = side if outer is None else self.conjunction(outer, side, span)
            value = self.value_arm(node, side)
            self.lane_guard = outer
        return value, body

    def conjunction(self, a: Expr, b: Expr, span: Span) -> Expr:
        """`a and b` lane by lane: a u1 tile where either side is one."""
        return Binary(shaped(U1, self.broadcast(a.type, b.type, span)), Op.LAND, a, b, span=span)

    def binary(self, op: Op, lhs: Expr, rhs: Expr, node: ast.AST) -> Expr:
        """Type check `lhs op rhs` with the design's arithmetic and build the node, folding literals."""
        if Kind.TOKEN in (lhs.dtype.kind, rhs.dtype.kind):
            raise self.opaque_token(f"`{op}`", node)
        lhs, rhs = self.numbered(op, lhs, rhs, node), self.numbered(op, rhs, lhs, node)
        lhs, rhs = self.counted(lhs, rhs), self.counted(rhs, lhs)
        if op not in INTEGER_ONLY:
            lhs, rhs = self.floated(lhs, rhs, node), self.floated(rhs, lhs, node)
        if op in COMPARISONS and self.mixed_integers(lhs, rhs):
            return self.compare_integers(op, lhs, rhs, node)
        left, right = lhs.dtype, rhs.dtype
        if Kind.PACKED in (left.kind, right.kind):
            raise self.error(
                node, f"`{op}` is not defined for {left} and {right}: call `krn.math`, or unpack the lanes"
            )
        if Kind.RATIONAL in (left.kind, right.kind):
            return self.rational_binary(op, lhs, rhs, node)
        if Kind.COMPLEX in (left.kind, right.kind):
            if op in (Op.EQ, Op.NE):
                return self.complex_equality(op, lhs, rhs, node)
            if (folded := self.folded_complex(op, lhs, rhs, node)) is not None:
                return folded
            lhs, rhs = self.complex_operands(op, lhs, rhs, node)
            left, right = lhs.dtype, rhs.dtype
        shift = op in (Op.SHL, Op.SHR)
        keeps = shift and not left.is_py and (right.is_int or right == PY_INT)
        dtype = left if keeps else self.arith.common(left, right)
        if dtype is None:
            hint = "int to float is never implicit; " if left.is_float != right.is_float else ""
            raise self.error(
                node, f"dtype mismatch in `{op}`: {left} and {right}; {hint}convert one side: {left}(x) or x.to({left})"
            )
        if op in INTEGER_ONLY and not (dtype.is_int or dtype == PY_INT):
            raise self.error(node, f"`{op}` is only defined for integers, got {dtype}")
        shape = self.broadcast(lhs.type, rhs.type, node)
        self.check_broadcast_effects((lhs, rhs), shape, node)
        compare = op in COMPARISONS or op in (Op.LAND, Op.LOR)
        if op in (Op.LAND, Op.LOR) and dtype != U1:
            raise self.error(node, f"`{op}` needs u1 operands, got {dtype}")
        if dtype in narrow_floats.FORMATS and (op in COMPARISONS or op in FLOAT_STEPS):
            return self.held_binary(op, dtype, lhs, rhs, node)
        if not dtype.arithmetic:
            raise self.stored_only(op, dtype, node)
        lhs, rhs = self.coerce(lhs, dtype, node), (rhs if shift else self.coerce(rhs, dtype, node))
        result: Dtype = U1 if compare else dtype
        span = self.module.span(node)
        if shift and isinstance(rhs, Const) and rhs.value < 0:
            raise self.error(node, f"shift by a negative constant {rhs.value}", ConstantShiftError)
        if isinstance(lhs, Const) and isinstance(rhs, Const) and op in FOLDS and self.foldable(op, dtype, lhs, rhs):
            if op in (Op.DIV, Op.MOD) and rhs.value == 0:
                raise self.error(node, "division by a constant zero", ConstantZeroDivisionError)
            value = FOLDS[op](lhs.value, rhs.value)
            return Const(result, value if dtype.is_py or compare else _wrap(dtype, value), span=span)
        return Binary(shaped(result, shape), op, lhs, rhs, span=span)

    @staticmethod
    def foldable(op: Op, dtype: Dtype, lhs: Const, rhs: Const) -> bool:
        """Whether two constants fold at capture: Python numbers, comparisons, and integers of one type.

        The result wraps as the device wraps it. A shift by the type's width or more does not fold, as devices disagree
        on it."""
        if dtype.is_py or op in (*COMPARISONS, Op.LAND, Op.LOR):
            return True
        scalar = not isinstance(lhs.type, TileType) and not isinstance(rhs.type, TileType)
        wide = op in (Op.SHL, Op.SHR) and isinstance(rhs.value, int) and rhs.value >= dtype.bits
        return scalar and dtype.is_int and dtype.standard and not wide

    def held_binary(self, op: Op, dtype: Dtype, lhs: Expr, rhs: Expr, node: ast.AST) -> Expr:
        """`lhs op rhs` of a float of 8 bits or fewer, computed in f32 and rounded once back."""
        first, second = (self.convert(F32, self.coerce(value, dtype, node), node) for value in (lhs, rhs))
        result = self.binary(op, first, second, node)
        return result if result.dtype == U1 else self.convert(dtype, result, node)

    @staticmethod
    def mixed_integers(lhs: Expr, rhs: Expr) -> bool:
        """Whether two scalar integers, neither a literal, differ in width or signedness."""
        if not (isinstance(lhs.type, Dtype) and isinstance(rhs.type, Dtype)):
            return False
        left, right = lhs.type, rhs.type
        literal = (isinstance(lhs, Const) and left.is_py) or (isinstance(rhs, Const) and right.is_py)
        integers = all(d.standard and (d.is_int or d == PY_INT) for d in (left, right))
        return integers and not literal and left != right

    def compare_integers(self, op: Op, lhs: Expr, rhs: Expr, node: ast.AST) -> Expr:
        """An exact comparison of integers of two types, both widened to one; a Python int is an i64."""
        span = self.module.span(node)
        if isinstance(lhs, Const) and isinstance(rhs, Const):
            return Const(U1, FOLDS[op](lhs.value, rhs.value), span=span)
        lhs, rhs = self.integer_operand(lhs), self.integer_operand(rhs)
        common = WIDENING.common(lhs.dtype, rhs.dtype)
        if common is None:
            return self.sign_first(op, lhs, rhs, node)
        return Binary(U1, op, self.widened(lhs, common), self.widened(rhs, common), span=span)

    def integer_operand(self, e: Expr) -> Expr:
        return Cast(I64, e, span=e.span) if e.type == PY_INT else e

    @staticmethod
    def widened(e: Expr, dtype: Dtype) -> Expr:
        """`e` as `dtype`, which holds every value of its type, so the conversion needs no check."""
        return e if e.dtype == dtype else Cast(dtype, e, span=e.span)

    def sign_first(self, op: Op, lhs: Expr, rhs: Expr, node: ast.AST) -> Expr:
        """A comparison of an unsigned 64-bit value with a signed one, whose sign decides first."""
        span = self.module.span(node)
        lhs, rhs = self.temporary(lhs), self.temporary(rhs)
        if lhs.dtype.kind is Kind.SINT:
            lhs, rhs, op = rhs, lhs, MIRRORED[op]
        zero = Const(rhs.dtype, 0, span=span)
        exact = Binary(U1, op, lhs, Cast(lhs.dtype, rhs, span=span), span=span)
        if op in (Op.LT, Op.LE, Op.EQ):
            return Binary(U1, Op.LAND, Binary(U1, Op.GE, rhs, zero, span=span), exact, span=span)
        return Binary(U1, Op.LOR, Binary(U1, Op.LT, rhs, zero, span=span), exact, span=span)

    def convert(self, dtype: Dtype, e: Expr, node: ast.AST) -> Expr:
        """An explicit conversion, `u64(x)` or `x.to(T)`; literals must fit, and a float goes toward zero."""
        if dtype == F64 and not self.target.has(Feature.FLOAT64):
            raise float64_refusal(self.target, self.module.span(node))
        if e.dtype == dtype:
            return e
        source = e.dtype
        if Kind.TOKEN in (dtype.kind, source.kind):
            raise self.opaque_token("a conversion", node)
        if Kind.RATIONAL in (dtype.kind, source.kind):
            return self.rational_conversion(dtype, e, node)
        if Kind.COMPLEX in (dtype.kind, source.kind):
            return self.complex_conversion(dtype, e, node)
        if Kind.PACKED in (dtype.kind, source.kind) and not all(
            d.kind is Kind.PACKED or (d.is_int and d.bits == 32) for d in (dtype, source)
        ):
            raise self.error(
                node,
                f"a packed word converts only to or from a 32-bit integer; from {source} to {dtype}; use pack(...)",
            )
        narrow = is_narrow(dtype) or is_narrow(source)
        if isinstance(e, Const) and not narrow:
            return Const(dtype, convert_constant(dtype, e.value, self.module.span(node)), span=e.span)
        return Cast(retype(e.type, dtype), e, span=self.module.span(node))

    def user_convert(self, dtype: Dtype, e: Expr, node: ast.AST) -> Expr:
        """A conversion the program wrote, checked as an operation is; the compiler's own use `convert`."""
        if (
            isinstance(e, Truncate)
            and e.operand.type == dtype
            and e.dtype.kind is dtype.kind
            and e.dtype.bits > dtype.bits
        ):
            return e.operand
        return self.checked(self.convert(dtype, e, node))

    def written_convert(self, dtype: Dtype, e: Expr, node: ast.Call, operand: ast.expr, target: ast.expr) -> Expr:
        """A conversion of `operand` to the type `target` names, spelled in the kernel.

        It is refused where it can never change the value, for the signature gives the operand that type in every
        call."""
        if (found := e.dtype) != dtype:
            made = self.user_convert(dtype, e, node)
            if isinstance(made, Cast) and made.operand is e:
                self.conversions[node] = (made, found, target)
            return made
        self.conversions[node] = (e, found, target)
        if _typed_by_language(e):
            raise self.error(
                node,
                f"this conversion changes nothing: the value is {dtype} on every device and for every argument; "
                "write the value alone",
            )
        if (param := self.typed_by_signature(operand, target, dtype)) is not None:
            raise self.error(
                node,
                f"this conversion changes nothing: the signature names `{ast.unparse(param)}`, so the value is "
                f"`{ast.unparse(target)}` in every call; write the value alone",
            )
        return self.user_convert(dtype, e, node)

    def typed_by_signature(self, operand: ast.expr, target: ast.expr, dtype: Dtype) -> ast.arg | None:
        """The parameter whose annotation gives `operand` the type `target` names in every call, or None.

        The operand is a parameter this function never reassigns, or elements of one, and the annotation and the target
        spell the type the same way. A Python `int` or `float` names no width and a union several types, so neither
        fixes one."""
        if (param := self.typed_parameter(operand)) is None or (annotation := param.annotation) is None:
            return None
        element = slice_args(annotation.slice)[0] if isinstance(annotation, ast.Subscript) else annotation
        generic = {n.id for n in ast.walk(annotation) if isinstance(n, ast.Name) and n.id in self.types}
        if generic:
            named = (target.id, element.id) if isinstance(target, ast.Name) and isinstance(element, ast.Name) else ()
            return param if named and named[0] == named[1] and named[0] in generic else None
        fixed = all(
            n.id not in self.env and n.id not in self.types and self.module.known(n.id) is not None
            for n in ast.walk(target)
            if isinstance(n, ast.Name)
        )
        try:
            named = self.module.resolve(annotation, self.types)
        except CaptureError:
            return None
        typed = (named.dtype if isinstance(named, TensorType) else named) == dtype and not dtype.is_py
        return param if fixed and typed else None

    def typed_parameter(self, node: ast.expr) -> ast.arg | None:
        """The parameter that `node` names or indexes, if never reassigned and annotated with one type."""
        match node:
            case ast.Name(id=name) | ast.Subscript(value=ast.Name(id=name)) if not self.assigned[name]:
                definition = self.frames[-1] if self.frames else self.entry_definition
            case _:
                return None
        param = next((p for p in parameters(definition) if p.arg == name), None) if definition else None
        if param is None or (annotation := param.annotation) is None or isinstance(annotation, ast.Constant):
            return None
        plain = len(union_members(annotation)) == 1 and annotation_head(annotation) not in ("tuple", "list")
        return param if plain else None

    def holds_floats(self, tensor: ast.expr) -> bool:
        """Whether the signature makes `tensor`, a parameter, a tensor of floats in every call."""
        annotation = param.annotation if (param := self.typed_parameter(tensor)) else None
        if not isinstance(annotation, ast.Subscript):
            return False
        element = slice_args(annotation.slice)[0]
        definition = self.frames[-1] if self.frames else self.entry_definition
        own = [p for p in definition.type_params if isinstance(p, ast.TypeVar)] if definition else []
        if isinstance(element, ast.Name) and element.id in self.types:
            bound = next((p for p in own if p.name == element.id and p.bound is not None), None)
            return bound is not None and not any(self.admits(self.module, bound, d) for d in (I32, U32, U1, C64))
        try:
            named = self.module.resolve(annotation, self.types)
        except CaptureError:
            return False
        return isinstance(named, TensorType) and named.dtype.is_float

    def dtype_arg(self, node: ast.expr) -> Dtype:
        """A number type argument: `T.f32`, `T.acc(a.dtype)`, or a `type[F]` field."""
        value = self.binding(node)
        if not isinstance(value, TypeVal):
            raise self.error(node, f"expected a number type like T.f32, got `{ast.unparse(node)}`")
        return value.dtype

    def math_constant(self, constant: MathConstant, node: ast.Subscript) -> Const:
        """`cte.ln2[x.dtype]`: a constant of `krn.math.cte` rounded once to the float type that indexes it."""
        index = self.binding(node.slice)
        if not isinstance(index, TypeVal) or not index.dtype.is_float:
            raise self.error(node.slice, f"`{ast.unparse(node.value)}` is indexed by a float type, such as `x.dtype`")
        return Const(index.dtype, constant.rounded(index.dtype), span=self.module.span(node))

    @staticmethod
    def wider(dtype: Dtype) -> Dtype:
        """The type a call computes in where its function has no form for `dtype`: `c64` for a complex type."""
        return C64 if dtype.is_complex else F32

    @staticmethod
    def float_of(dtype: Dtype) -> Dtype | None:
        """The float a function of the reals computes an integer or a fraction in, else None."""
        if dtype.is_rational:
            return F64 if part_of(dtype).bits > 16 else F32
        return FLOAT_OF.get(dtype) if dtype.is_int else None

    def held_float(self, dtype: Dtype) -> Dtype | None:
        """`float_of` on this target: with no f64, a `q64` computes in f32 and a `q128` is refused by name."""
        return F32 if dtype == Q64 and not self.target.has(Feature.FLOAT64) else self.float_of(dtype)

    def admits(self, module: Module, typevar: ast.TypeVar, dtype: Dtype) -> bool:
        """Whether the bound of a type parameter admits the number type `dtype`, or no bound is written."""
        if typevar.bound is None or dtype.is_py:
            return True
        sketch = to_sketch(dtype)
        for bound in bound_classes(module, union_members(typevar.bound)):
            if get_origin(bound) is not None and sketch == bound:
                return True
            if isinstance(bound, type) and issubclass(get_origin(sketch) or sketch, bound):
                return True
        return False

    def where(self, condition: Expr, x: Expr, y: Expr, site: Span) -> Expr:
        """Select `x` where the condition holds and `y` elsewhere; `site` is where the step is written."""
        if condition.dtype != U1:
            raise self.error(site, f"`where` needs a u1 condition, got {condition.type}; compare with <, > or ==")
        dtype = self.arith.common(x.dtype, y.dtype)
        if dtype is None:
            raise self.error(site, f"`where` branches have types {x.type} and {y.type}; convert one with .to(...)")
        shape = self.broadcast(condition.type, x.type, site)
        shape = self.broadcast(shaped(U1, shape), y.type, site)
        self.check_broadcast_effects((condition, x, y), shape, site)
        x, y = self.coerce(x, dtype, site), self.coerce(y, dtype, site)
        return Select(shaped(dtype, shape), condition, x, y, span=site)

    def lane_bits(self, value: Expr, lane: Dtype, node: ast.AST) -> Expr:
        """A lane's bit pattern as a u32; a negative lane adds its width first, in i32, to not overflow."""
        if lane.kind is not Kind.SINT:
            return self.convert(U32, value, node)
        wide = self.convert(I32, value, node)
        negative = self.binary(Op.LT, wide, Const(I32, 0, span=wide.span), node)
        width = self.binary(Op.ADD, wide, Const(I32, 1 << lane.bits, span=wide.span), node)
        return self.convert(U32, Select(I32, negative, width, wide, span=wide.span), node)

    def lane_value(self, bits: Expr, lane: Dtype, node: ast.AST) -> Expr:
        """A lane of type `lane` from its bit pattern, whose top bit is the sign of a signed one."""
        if lane.kind is not Kind.SINT:
            return self.convert(lane, bits, node)
        wide = self.convert(I32, bits, node)
        negative = self.binary(Op.GE, wide, Const(I32, 1 << (lane.bits - 1), span=wide.span), node)
        width = self.binary(Op.SUB, wide, Const(I32, 1 << lane.bits, span=wide.span), node)
        return self.convert(lane, Select(I32, negative, width, wide, span=wide.span), node)

    def call_code_bits(self, node: ast.Call) -> Expr:
        """The code of a float of 8 bits or fewer, which every one of them holds as a byte."""
        value = self.expr(self.arguments(node, ("x",))["x"])
        if not is_narrow(value.dtype) or value.shape:
            raise self.error(node, "`code_bits` reads the code of one float of 8 bits or fewer")
        return Bitcast(U8, value, span=self.module.span(node))

    def call_bitcast(self, node: ast.Call) -> Expr:
        """`bitcast(x, dtype)`: the bits of `x` read as `dtype`, of the same width, with no conversion."""
        args = self.arguments(node, ("value", "dtype"))
        return self.bitcast_to(self.expr(args["value"]), self.dtype_arg(args["dtype"]), node)

    def bitcast_to(self, value: Expr, dtype: Dtype, node: ast.AST) -> Expr:
        """The bits of `value` as `dtype`, both floats of 16, 32 or 64 bits or integers, of one width."""
        source = value.dtype
        held = all(d.kind in (Kind.UINT, Kind.SINT) or (d.kind is Kind.FLOAT and d.bits >= 16) for d in (source, dtype))
        if not held or source.bits != dtype.bits:
            raise self.error(
                node,
                f"bitcast reads the bits of one number as another of the same width, not {source} as {dtype}: convert "
                "the value with .to(...) first",
            )
        if source == dtype:
            return value
        return Bitcast(retype(value.type, dtype), value, span=self.module.span(node))

    def method_bit_length(self, base: Expr, node: ast.Call) -> Expr:
        """The bits that a number known at capture takes, by which a kernel counts its rounds."""
        self.arguments(node, ())
        if not isinstance(base, Const) or not isinstance(base.value, int):
            raise self.error(
                node, "`bit_length` reads a number known at capture: use `math.leading_zeros` for any other"
            )
        return Const(PY_INT, base.value.bit_length(), span=self.module.span(node))

    def method_to(self, base: Expr, node: ast.Call) -> Expr:
        """`x.to(dtype)` converts every element, a float rounded once to nearest."""
        if node.keywords or len(node.args) != 1:
            raise self.error(node, "krn's `.to` takes a dtype; devices are chosen with the launch")
        dtype = self.dtype_arg(node.args[0])
        if self.rounds_twice(base.dtype, dtype):
            ends = self.ends_inside(base.dtype, F32)
            return self.call_row(ROUNDED_FILE, "counted_nearest", [base, node.args[0], *ends], node)
        receiver = node.func.value if isinstance(node.func, ast.Attribute) else node.func
        return self.written_convert(dtype, base, node, receiver, node.args[0])

    @staticmethod
    def rounds_twice(source: Dtype, dtype: Dtype) -> bool:
        """Whether the plain conversion of an integer type to a float type would round twice."""
        return dtype == BF16 and source.is_int and source.bits - int(source.kind is Kind.SINT) > F32.man + 1

    @staticmethod
    def ends_inside(integer: Dtype, floating: Dtype) -> list[ast.expr]:
        """The lowest and the highest value of a float type in the range of an integer type, as literals."""
        signed = integer.kind is Kind.SINT
        top = integer.bits - int(signed)
        highest = min(2.0**top - 2.0 ** max(top - floating.man - 1, 0), floating.max_finite)
        lowest = max(-(2.0**top), -floating.max_finite) if signed else 0.0
        return [ast.Constant(value=lowest), ast.Constant(value=highest)]

    def method_dtype(self, base: Expr, node: ast.Call) -> Expr:
        """`x.dtype(value)` is `value` in the element type of `x`."""
        if base.dtype.is_complex:
            return self.complex_from_parts(base.dtype, node)
        if base.dtype.is_rational:
            return self.rational_from_parts(base.dtype, node)
        args = self.arguments(node, ("value",))
        return self.user_convert(base.dtype, self.expr(args["value"]), node)

    def rounded(self, value: Expr, dtype: Dtype, node: ast.AST) -> Expr:
        """`value` in the type of the tensor it is stored in, converted as a C assignment does."""
        found = value.dtype
        return self.convert(dtype, value, node) if stores_as(found, dtype) else value
