"""Integers in 32 bits, wherever their numbers fit.

A GPU works out a 64-bit integer in several steps, and those steps, not the memory, held back small loops: a sum over
the middle axis of 100 x 100 x 100 float16 values went from 14.6 to 3.9 us on an M5 Ultra and from 9.2 to 4.9 on an M4
Pro (2026-12-23). `Ranges` says what fits. An index into a narrow tensor always does: it is a sum of products, so its
low half follows from the low halves of its parts, whatever they hold. No launch takes a negative stride, so the
unsigned half is the index itself, and a load extends that one for free, while the sign of an i32 costs an instruction a
load (gelu of 100 x 100: 5.3 against 3.9 us, M4 Pro)."""

from collections.abc import Sequence
from dataclasses import replace

from ....compiler.dtypes import I32, I64, PY_INT, U1, U32, U64, Dtype
from ....compiler.ir import Fn
from ....compiler.ir import Op as Arith
from ..builder import Rewriter
from ..context import Context, Pass
from ..ops import (
    COMPARISONS,
    OWN_COUNTER,
    AllocLocal,
    AllocShared,
    Atomic,
    Binary,
    Cast,
    CastKind,
    Condition,
    For,
    If,
    Load,
    Math,
    Op,
    Select,
    Store,
    Unary,
    While,
    Yield,
)
from ..regions import Decision, Kernel, Region, walk
from ..types import PtrType, Space, Type, element
from ..values import Value
from .ranges import Ranges
from .tiles import prune

WIDE = (I64, U64, PY_INT)
RING = {
    Arith.ADD: Arith.WADD,
    Arith.SUB: Arith.WSUB,
    Arith.MUL: Arith.WMUL,
    Arith.WADD: Arith.WADD,
    Arith.WSUB: Arith.WSUB,
    Arith.WMUL: Arith.WMUL,
    Arith.AND: Arith.AND,
    Arith.OR: Arith.OR,
    Arith.XOR: Arith.XOR,
}
"""The operators whose low half the low halves of their operands determine, each as it wraps."""


class WidthsPass(Pass):
    """Works out integers in 32 bits on a target whose loads extend a 32-bit index themselves."""

    def run(self, kernel: Kernel, context: Context) -> Kernel:
        if not context.target.extends_index:
            return kernel
        rewrite = _Narrowed(kernel, context)
        made = rewrite.run(kernel)
        return prune(replace(made, decisions=(*made.decisions, *rewrite.used.values())))


class _Narrowed(Rewriter):
    """The rewrite of one kernel.

    low: the low half of each 64-bit integer, a u32 of the new kernel.
    halves: for each open region, which of the values its end hands on are such halves."""

    def __init__(self, kernel: Kernel, context: Context) -> None:
        narrow = {each.name for each in context.facts if each.narrow}
        self.arrays = {param for param in kernel.params if param.name in narrow and _has_addresses(param.type)}
        self.arrays |= {op.results[0] for op in walk(kernel.body) if isinstance(op, AllocLocal | AllocShared)}
        self.ranges = Ranges(kernel, context)
        self.low: dict[Value, Value] = {}
        self.halves: list[tuple[bool, ...]] = []
        self.used: dict[Value, Decision] = {}

    def copy(self, op: Op) -> None:
        """Emit `op` over 32-bit integers where they do, and the low half of a 64-bit integer it makes."""
        with self.builder.at(op.span):
            if not (op.results and _is_wide(op.results[0])):
                super().copy(self._over_halves(op))
                return
            result, half = op.results[0], self._half(op)
            if half is None:
                super().copy(self._over_halves(op))
                self._enter(result, result)
                return
            self.low[result] = half
            if self._fits(result):
                self.bind(result, self._whole(result))
            else:
                super().copy(op)

    def rewrite_region(self, region: Region, args: Sequence[Value] | None = None) -> Region:
        with self.builder.region(region.args if args is None else args) as scope:
            entering = self.kernel.params if region is self.kernel.body else region.args
            for old, new in zip(entering, args or entering, strict=True):
                self._enter(old, new)
            for op in region.ops:
                self.visit(op)
        return scope.region

    def visit_Condition(self, op: Condition) -> None:
        self.builder.emit(replace(op, pred=self.lookup(op.pred), values=self._handed(op.values, self.halves[-1])))

    def visit_For(self, op: For) -> None:
        """A loop whose carried values are halves where they fit, and whose counter has the type of its index where one
        step past its stop still fits there."""
        index, *carried = op.body.args
        halves = tuple(map(self._fits, carried))
        kinds = (U32, I32) if _is_wide(index) else (element(index.type),)
        kind = None if op.level.distributed else next((kind for kind in kinds if self.ranges.counts(op, kind)), None)
        start, stop, step = (
            self._as(value, kind) if _is_wide(index) and kind else self.lookup(value)
            for value in (op.start, op.stop, op.step)
        )
        args = (self.fresh(index, start.type), *self._fresh(carried, halves))
        made = replace(
            op,
            start=start,
            stop=stop,
            step=step,
            inits=self._handed(op.inits, halves),
            body=self._inside(op.body, args, halves),
            results=self._fresh(op.results, halves),
            attrs=(*op.attrs, OWN_COUNTER) if kind else op.attrs,
        )
        self._emit(op, made)

    def visit_If(self, op: If) -> None:
        halves = tuple(map(self._fits, op.results))
        cond, results = self.lookup(op.cond), self._fresh(op.results, halves)
        then, orelse = (self._inside(region, (), halves) for region in (op.then, op.orelse))
        self._emit(op, replace(op, cond=cond, then=then, orelse=orelse, results=results))

    def visit_While(self, op: While) -> None:
        passed = op.cond.ops[-1].operands()[1:]
        pairs = zip(op.cond.args, passed, strict=True)
        halves = tuple(self._fits(arg) and self._fits(value) for arg, value in pairs)
        inits, results = self._handed(op.inits, halves), self._fresh(op.results, halves)
        cond, body = (self._inside(region, self._fresh(region.args, halves), halves) for region in (op.cond, op.body))
        self._emit(op, replace(op, inits=inits, cond=cond, body=body, results=results))

    def visit_Yield(self, op: Yield) -> None:
        self.builder.emit(replace(op, values=self._handed(op.values, self.halves[-1])))

    def _as(self, value: Value, kind: Dtype) -> Value:
        """The integer `value` as one of the 32-bit type `kind`, which holds it. A constant stays one."""
        least, most = self.ranges[value]
        return self.builder.const(least, kind) if least == most else self._cut(self._part(value), kind)

    def _cut(self, value: Value, type_: Type = U32) -> Value:
        return value if value.type == type_ else self.builder.cast(value, type_, CastKind.WRAP)

    def _emit(self, op: Op, made: Op) -> None:
        """Emit the loop or branch `made` of `op`, and what its results are after it."""
        self.builder.emit(made)
        with self.builder.at(op.span):
            for old, new in zip(op.results, made.results, strict=True):
                self._enter(old, new)

    def _enter(self, old: Value, new: Value) -> None:
        """Let `new` stand for `old`: whole, or in 32 bits where a 64-bit integer fits them."""
        self.bind(old, new)
        if _is_wide(old):
            self.low[old] = self._cut(new)
            if not _is_wide(new):
                self.bind(old, self._whole(old))

    def _fits(self, value: Value) -> bool:
        """Whether the low half of `value` holds it, with its sign or without one."""
        return _is_wide(value) and (self.ranges.fits(U32, value) or self.ranges.fits(I32, value))

    def _fresh(self, values: Sequence[Value], halves: Sequence[bool]) -> tuple[Value, ...]:
        return tuple(self.fresh(value, U32 if half else None) for value, half in zip(values, halves, strict=True))

    def _half(self, op: Op) -> Value | None:
        """The low half of the integer `op` makes from the low halves of its parts, None where they do not say it."""
        build, ranges = self.builder, self.ranges
        least, most = ranges[op.results[0]]
        if least == most:
            return build.const(least % (1 << U32.bits), U32)
        match op:
            case Binary(op=Arith.MUL | Arith.WMUL) if (1, 1) in (ranges[op.lhs], ranges[op.rhs]):
                return self._part(op.rhs if ranges[op.lhs] == (1, 1) else op.lhs)
            case Binary() if op.op in RING or op.op in (Arith.SHL, Arith.DIV, Arith.MOD, Arith.SHR):
                exact = () if op.op in RING else (op.rhs,) if op.op is Arith.SHL else (op.lhs, op.rhs)
                whole = ranges.fits(U32, *exact)
                return build.binary(RING.get(op.op, op.op), *map(self._part, (op.lhs, op.rhs))) if whole else None
            case Math(fn=Fn.MAXIMUM | Fn.MINIMUM) if read := self._together(*op.args):
                return self._cut(build.math(op.fn, *read))
            case Unary(op=Arith.NEG):
                return build.binary(Arith.WSUB, build.const(0, U32), self._part(op.x))
            case Unary(op=Arith.INVERT):
                return build.unary(op.op, self._part(op.x))
            case Select():
                return build.select(self.lookup(op.cond), self._part(op.then), self._part(op.other))
            case Cast() if op.kind is not CastKind.BITCAST and element(op.x.type).is_int:
                return self._part(op.x)
        return None

    def _handed(self, values: Sequence[Value], halves: Sequence[bool]) -> tuple[Value, ...]:
        return tuple(self._part(v) if half else self.lookup(v) for v, half in zip(values, halves, strict=True))

    def _inside(self, region: Region, args: Sequence[Value], halves: tuple[bool, ...]) -> Region:
        """`region` over `args`, whose end hands on the low half of each value of `halves`."""
        self.halves.append(halves)
        made = self.rewrite_region(region, args)
        self.halves.pop()
        return made

    def _over_halves(self, op: Op) -> Op:
        """`op` over the 32-bit forms of its 64-bit integers, where those give it the same result."""
        match op:
            case Atomic() | Load() | Store() if op.ptr in self.arrays and op.index.type in (*WIDE, I32):
                self._note(op)
                return replace(op, index=self._part(op.index))
            case Binary() if op.op in COMPARISONS and _is_wide(op.lhs) and (read := self._together(op.lhs, op.rhs)):
                return replace(op, lhs=read[0], rhs=read[1])
            case Cast() if op.kind is not CastKind.BITCAST and _is_wide(op.x) and not _is_wide(op.results[0]):
                target = element(op.results[0].type)
                if target.is_int and target != U1:
                    return replace(op, x=self._part(op.x), kind=CastKind.WRAP)
                return replace(op, x=read[0]) if (read := self._together(op.x)) else op
        return op

    def _note(self, op: Atomic | Load | Store) -> None:
        if op.ptr in self.kernel.params and op.ptr not in self.used:
            why = "the layout bounds the final offset including the view origin and pointer alignment"
            what = f"{op.ptr.name} uses u32 element offsets"
            self.used[op.ptr] = Decision("offsets", what, why, op.span, value="u32")

    def _part(self, value: Value) -> Value:
        """The low half of any integer, as a u32."""
        return self.low.get(value) or self._cut(self.lookup(value))

    def _together(self, *values: Value) -> tuple[Value, ...] | None:
        """The integers as 32-bit ones of one type, None where no such type holds every number of them all."""
        kind = next((kind for kind in (U32, I32) if self.ranges.fits(kind, *values)), None)
        return None if kind is None else tuple(self._as(value, kind) for value in values)

    def _whole(self, value: Value) -> Value:
        """The 64-bit integer that the low half of `value` holds. A constant stays one."""
        least, most = self.ranges[value]
        if least == most:
            return self.builder.const(least, value.type)
        kind = U32 if self.ranges.fits(U32, value) else I32
        return self.builder.cast(self._cut(self.low[value], kind), value.type)


def _has_addresses(type_: Type) -> bool:
    """Whether a parameter points at launch elements that each have an address of their own."""
    return isinstance(type_, PtrType) and type_.space is Space.GLOBAL and not type_.dtype.sub_byte


def _is_wide(value: Value) -> bool:
    return value.type in WIDE


__all__ = ["WidthsPass"]
