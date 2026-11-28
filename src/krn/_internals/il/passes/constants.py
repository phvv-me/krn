"""The constants pass: single assignment, and each constant with the reason it is one (W3).

The bridge hands over today's mutable locals as `local.get` and `local.set`, and leaves every loop, branch and `while`
as a region that carries nothing. This pass turns the names into single-assignment values, as MLIR's `scf` does:

- a name stored in a loop and defined before it is a region argument of that loop (a `for` carried value, or a `while`
  one); a name first defined inside the body is a value of the pass it is defined in, never a carry;
- a name assigned in an `if` and defined before it, or assigned in both arms, is a result of the `if`; a name assigned
  in one arm only and not defined before is local to that arm, and a read of it after the `if` is refused by name.

Constness is per definition (owner, 2026-11-26: "we try to make everything a constant"). A value whose operands are all
constants is a constant, whatever the number of times its name is assigned, and its provenance says why:

- `literal`: written in the source (a cast of a literal stays one);
- `argument`: an entry argument keyed by its launch value, because it is declared `Const` (a pin) or reaches a place
  where a constant pays (a loop step, the block's threads, an exponent). Such an argument leaves `Kernel.params`;
- `derived`: computed from constants, with the expression as text (`tile / threads`);
- `target`: a fact of the target (`group_width`, `shared_bytes`, `wide_store_bytes`, `resident_blocks`, `matrix_unit`,
  `lanes`) or of its launch (`threads`).

A value carried by a loop, or read from data, is a variable. An `if` on a constant condition keeps its taken arm alone.
Every constant stands at the top of its body, once for each value, type, provenance and name.

The pass is idempotent and reads no local, so a pass that mints constants (tiles: `per_thread = tile / threads`) folds
them by running it again, and `TargetFacts` is where each reads the target.
"""

import operator
from collections.abc import Collection, Mapping
from dataclasses import replace
from types import MappingProxyType
from typing import ClassVar

from krn._internals.dataclass import node
from krn.compiler.dtypes import I32, U1, Dtype, Kind
from krn.compiler.ir import Op as Arith
from krn.errors import CaptureError

from .. import ops
from ..builder import Builder, Rewriter
from ..context import Context, Pass, Refusal
from ..ops import ARITH_NAMES, CastKind, Op, argument_constants
from ..regions import Decision, Function, Kernel, Launch, Region, defs, kernel_ops, max_id, remap_region, walk
from ..types import FactType, Type
from ..values import ConstValue, Ids, Provenance, ProvenanceKind, Value

_COMPARE = {
    Arith.LT: operator.lt,
    Arith.LE: operator.le,
    Arith.GT: operator.gt,
    Arith.GE: operator.ge,
    Arith.EQ: operator.eq,
    Arith.NE: operator.ne,
}
_BITWISE = {Arith.AND: operator.and_, Arith.OR: operator.or_, Arith.XOR: operator.xor}
_WRAPPING = {
    Arith.ADD: operator.add,
    Arith.WADD: operator.add,
    Arith.SUB: operator.sub,
    Arith.WSUB: operator.sub,
    Arith.MUL: operator.mul,
    Arith.WMUL: operator.mul,
}
POWERS = frozenset({"pow", "powi", "pown"})  # the names of the intrinsics `x ** p` reaches, whose exponent is a place
_PURE = (ops.Binary, ops.Unary, ops.Select, ops.Cast, ops.Const)  # what the cone of a constant place may pass through


def _integral(type_: Type) -> bool:
    """Whether a type is a scalar integer, a bool included, which the folds compute exactly."""
    return isinstance(type_, Dtype) and (type_.is_int or type_.kind is Kind.PY_INT)


def _wrap(dtype: Dtype, number: int) -> int:
    """`number` as `dtype` holds it, modulo 2**bits; a Python int has no width."""
    if dtype.kind is Kind.PY_INT:
        return number
    span = 1 << dtype.bits
    wrapped = number % span
    return wrapped - span if dtype.kind is Kind.SINT and wrapped >= span >> 1 else wrapped


def _identifier(name: str) -> str:
    """A value's name as the text prints it: letters, digits and underscores (a struct field `spans.starts` is
    `spans_starts`). The provenance of an argument keeps the dotted name."""
    return "".join(c if c.isalnum() or c == "_" else "_" for c in name)


def _as_type(dtype: Dtype, number: int) -> ConstValue:
    """A computed integer as the constant of `dtype`: a bool for `u1`."""
    return bool(number & 1) if dtype == U1 else _wrap(dtype, number)


class Arithmetic:
    """The compile-time value of an operation over constants, or None where it is not computed here: a float result
    (rounding belongs to the device), a division by zero, an overflow of a checked conversion."""

    @staticmethod
    def binary(op: Arith, lhs: ConstValue, rhs: ConstValue, operand: Type, result: Type) -> ConstValue | None:
        if op in _COMPARE:
            if isinstance(lhs, str) != isinstance(rhs, str) or (
                isinstance(lhs, str) and op not in (Arith.EQ, Arith.NE)
            ):
                return None
            return bool(_COMPARE[op](lhs, rhs))
        if op is Arith.LAND:
            return bool(lhs and rhs)
        if op is Arith.LOR:
            return bool(lhs or rhs)
        if not (isinstance(result, Dtype) and _integral(result) and isinstance(lhs, int) and isinstance(rhs, int)):
            return None
        a, b = int(lhs), int(rhs)
        bits = None if result.kind is Kind.PY_INT else result.bits
        match op:
            case _ if op in _WRAPPING:
                number = _WRAPPING[op](a, b)
            case _ if op in _BITWISE:
                number = _BITWISE[op](a, b)
            case Arith.DIV | Arith.MOD:
                if b == 0:
                    return None
                number = a // b if op is Arith.DIV else a % b
            case Arith.SHL:
                if b < 0:
                    return None
                number = 0 if bits is not None and b >= bits else a << b
            case Arith.SHR:
                if b < 0:
                    return None
                number = (-1 if a < 0 else 0) if bits is not None and b >= bits else a >> b
            case Arith.MUL_OVERFLOWS:
                return isinstance(operand, Dtype) and operand.kind is not Kind.PY_INT and a * b != _wrap(operand, a * b)
            case _:
                return None
        return _as_type(result, number)

    @staticmethod
    def unary(op: Arith, x: ConstValue, result: Type) -> ConstValue | None:
        if op is Arith.NOT:
            return not x
        if isinstance(x, float) and op is Arith.NEG:
            return -x
        if not (isinstance(result, Dtype) and _integral(result) and isinstance(x, int)):
            return None
        return _as_type(result, -int(x) if op is Arith.NEG else ~int(x))

    @staticmethod
    def cast(x: ConstValue, kind: CastKind, result: Type) -> ConstValue | None:
        """An integer in another integer type: a conversion keeps the value and refuses to fold one that does not fit
        (the device raises or saturates), a wrapping cast keeps the low bits."""
        if not (isinstance(result, Dtype) and _integral(result) and isinstance(x, int) and result != U1):
            return None
        match kind:
            case CastKind.WRAP:
                return _wrap(result, int(x))
            case CastKind.CONVERT:
                return int(x) if _wrap(result, int(x)) == int(x) else None
            case CastKind.BITCAST:
                return None


@node
class Fact:
    """A target fact as a constant: its number or enum member name, and its type."""

    value: ConstValue
    type: Type


class TargetFacts:
    """The numbers a pass reads from the target, each a constant of provenance `target` in the planned text.

    The integers are the target's own (`krn.facts.targets.Target`): `group_width`, the lanes of a group; `shared_bytes`,
    the block-shared memory; `wide_store_bytes`, the widest access one lane makes; `resident_blocks`, the blocks a
    launch may hold at once, which a chunked reduction aims at. `threads` is the threads of a block the launch chose.
    An enum fact holds the member's value as a string, so `eq(matrix_unit, const "simdgroup_8x8")` folds:
    `matrix_unit` is the unit a product forms on and `lanes` is how the target's threads run together.
    """

    INTEGERS = ("group_width", "shared_bytes", "wide_store_bytes", "resident_blocks")
    ENUMS: ClassVar[Mapping[str, str]] = MappingProxyType({"matrix_unit": "MatrixUnit", "lanes": "Lanes"})
    NAMES = (*INTEGERS, "threads", *ENUMS)

    def __init__(self, context: Context) -> None:
        self.context = context

    def get(self, name: str) -> Fact:
        target = self.context.target
        if name == "threads":
            return Fact(value=self.context.threads, type=I32)
        if name in self.INTEGERS:
            return Fact(value=getattr(target, name), type=I32)
        if name in self.ENUMS:
            return Fact(value=str(getattr(target, name)), type=FactType(self.ENUMS[name]))
        raise KeyError(f"no target fact named {name!r}; the facts are {', '.join(self.NAMES)}")

    def emit(self, builder: Builder, name: str) -> Value:
        """The fact as a named constant built into `builder`."""
        fact = self.get(name)
        return builder.fact(name, fact.value, fact.type)


def assigned(*regions: Region) -> list[str]:
    """The names the regions set, in order of first appearance, nested regions included."""
    return list(dict.fromkeys(op.name for region in regions for op in walk(region) if isinstance(op, ops.LocalSet)))


def diverges(region: Region) -> bool:
    """Whether every path through the region ends in a raise, so that nothing flows out of it."""
    return any(isinstance(op, ops.Raise) and op.ends_region for op in region.ops)


def definite(region: Region) -> set[str]:
    """The names every path through the region that reaches its end sets: its own sets and those both arms of one of
    its branches set. An arm that always raises reaches no end, so the other arm's names are definite."""
    names: set[str] = set()
    for op in region.ops:
        match op:
            case ops.LocalSet():
                names.add(op.name)
            case ops.If() if diverges(op.then):
                names |= definite(op.orelse)
            case ops.If() if diverges(op.orelse):
                names |= definite(op.then)
            case ops.If():
                names |= definite(op.then) & definite(op.orelse)
    return names


def demanded_arguments(kernel: Kernel) -> dict[str, str]:
    """The integer entry arguments that reach a place where a constant pays, by the name of that place.

    The places are a loop's step, the block's threads and the exponent of an integer power, which unrolls (tile
    extents, capacities and allocation shapes are integers of the operation already). An argument reaches one through
    arithmetic that reads constants and arguments alone."""
    table = defs(kernel)
    places = [(op.step, "a loop step") for op in kernel_ops(kernel) if isinstance(op, ops.For)]
    places += [(extent, "the block's threads") for extent in kernel.launch.block]
    places += [
        (op.args[1], "an exponent")
        for op in kernel_ops(kernel)
        if isinstance(op, ops.Intrinsic) and op.name.rsplit(".", 1)[-1] in POWERS and len(op.args) == 2
    ]
    found: dict[str, str] = {}
    for start, place in places:
        pending, seen = [start], set()
        while pending:
            value = pending.pop()
            if value in seen:
                continue
            seen.add(value)
            definition = table.get(value)
            if definition is None:
                if value in kernel.params and _integral(value.type) and value.name:
                    found.setdefault(value.name, place)
            elif isinstance(definition, _PURE):
                pending.extend(definition.operands())
    return found


class ConstantsPass(Pass):
    """Single assignment, folded constants and their provenance.

    values: the launch's value of every scalar entry argument, by name. The pass keys by value the ones that pay:
        every pin, and every integer that `demanded_arguments` finds.
    pins: the entry arguments declared `Const`. A pin the launch gives no value, or that the body stores, is refused.
    """

    def __init__(self, values: Mapping[str, ConstValue] | None = None, pins: Collection[str] = ()) -> None:
        self.values = dict(values or {})
        self.pins = frozenset(pins)

    def run(self, kernel: Kernel, context: Context) -> Kernel:
        if missing := sorted(self.pins - self.values.keys()):
            raise Refusal(
                f"argument `{missing[0]}`", "is declared `Const`, but the launch supplies no value for it", None
            )
        keyed = {name: "it is declared `Const`" for name in sorted(self.pins)}
        while True:
            result = Folder(context, {n: self.values[n] for n in keyed}, keyed, self.pins).run(kernel)
            wanted = {
                name: f"it reaches {place}"
                for name, place in demanded_arguments(result).items()
                if name in self.values and name not in keyed
            }
            if not wanted:
                return result
            keyed |= wanted


class Folder(Rewriter):
    """The rewrite of one kernel: names to values, constants to the top, branches on constants to their taken arm."""

    def __init__(
        self, context: Context, keyed: Mapping[str, ConstValue], reasons: Mapping[str, str], pins: frozenset[str]
    ) -> None:
        self.context = context
        self.keyed = keyed
        self.reasons = reasons
        self.pins = pins
        self.in_function = False
        self.decisions: list[Decision] = []
        self.hints: dict[int, str] = {}
        self._reset()

    def _reset(self) -> None:
        """The state of one body: the kernel's, or one IL function's."""
        self.names: dict[str, Value] = {}
        self.known: dict[Value, ConstValue] = {}
        self.provenance: dict[Value, Provenance] = {}
        self.texts: dict[Value, str] = {}
        self.interned: dict[tuple[type, str, Type, Provenance, str | None], Value] = {}
        self.constants: list[ops.Const] = []

    # the kernel

    def run(self, kernel: Kernel) -> Kernel:
        self.kernel = kernel
        self.env = {}
        self.builder = Builder(Ids(max_id(kernel) + 1))
        self.decisions = []
        self.hints = {}
        self._reset()
        runtime = self._key(kernel)
        body = self.rewrite_region(kernel.body)
        launch = Launch(tuple(map(self.lookup, kernel.launch.grid)), tuple(map(self.lookup, kernel.launch.block)))
        body = self._with_constants(body, (*launch.grid, *launch.block))
        functions = tuple(self._function(f) for f in kernel.functions)
        done = replace(
            kernel,
            params=runtime,
            launch=launch,
            body=body,
            functions=functions,
            decisions=(*kernel.decisions, *self.decisions),
        )
        return self._named(done)

    def _key(self, kernel: Kernel) -> tuple[Value, ...]:
        """Bind each keyed argument to a constant, and return the parameters that stay runtime values.

        A keyed argument is a pin or a demanded integer, or an entry int that the capture already folded: the bridge
        brought its constant, and the parameter of the same name leaves the signature with it."""
        folded = {_identifier(name): value for name, value in argument_constants(kernel).items()}
        runtime = []
        for param in kernel.params:
            if (name := param.name) is None:
                runtime.append(param)
                continue
            if name in self.keyed:
                value, why = self.keyed[name], self.reasons[name]
            elif _identifier(name) in folded:
                value, why = folded[_identifier(name)], "the capture folded it to a constant of its launch value"
            else:
                runtime.append(param)
                continue
            self.bind(param, self._const(value, param.type, Provenance.argument(name), _identifier(name)))
            reason = f"keyed by value, so it leaves the entry signature: {why}"
            self.decisions.append(Decision("constants", f"argument {name} = {value}", reason))
        return tuple(runtime)

    def _function(self, function: Function) -> Function:
        """An IL function's body, in a scope of its own: its parameters are locals of its own, so a pin of the kernel
        entry is not stored by a store to a parameter of the same name here."""
        self._reset()
        self.in_function = True
        body = self._with_constants(self.rewrite_region(function.body), ())
        self.in_function = False
        return replace(function, body=body)

    def _with_constants(self, body: Region, roots: tuple[Value, ...]) -> Region:
        """`body` with the constants it reads, those a name or an argument keeps, and the keyed arguments on top."""
        used = {operand for op in walk(body) for operand in op.operands()} | set(roots)
        kept = [c for c in self.constants if self._kept(c, used)]
        return Region(body.args, (*kept, *body.ops))

    @staticmethod
    def _kept(constant: ops.Const, used: set[Value]) -> bool:
        (result,) = constant.results
        kind = constant.provenance.kind
        return (
            result in used
            or kind is ProvenanceKind.ARGUMENT
            or (result.name is not None and kind in (ProvenanceKind.LITERAL, ProvenanceKind.DERIVED))
        )

    def _named(self, kernel: Kernel) -> Kernel:
        """The kernel with the Python name of each value that has none, the local its value was first stored to."""
        renamed: dict[Value, Value] = {}

        def rename(value: Value) -> Value:
            if value not in renamed:
                hint = self.hints.get(value.id)
                renamed[value] = replace(value, name=hint) if value.name is None and hint else value
            return renamed[value]

        return replace(
            kernel,
            params=tuple(map(rename, kernel.params)),
            launch=Launch(tuple(map(rename, kernel.launch.grid)), tuple(map(rename, kernel.launch.block))),
            body=remap_region(kernel.body, rename),
            functions=tuple(
                replace(f, params=tuple(map(rename, f.params)), body=remap_region(f.body, rename))
                for f in kernel.functions
            ),
        )

    # constants

    def _const(self, value: ConstValue, type_: Type, provenance: Provenance, name: str | None = None) -> Value:
        """The one constant of this value, type, provenance and name, built at the top of the body."""
        key = (type(value), repr(value), type_, provenance, name)
        if (found := self.interned.get(key)) is None:
            found = self.builder.value(type_, name)
            self.interned[key] = found
            self.constants.append(ops.Const(value, provenance, results=(found,)))
            self.known[found] = value
            self.provenance[found] = provenance
        return found

    def _derived(self, result: Value, value: ConstValue, text: str) -> None:
        """Bind `result` to the constant `value`, computed from constants as `text` says."""
        const = self._const(value, result.type, Provenance.derived(text))
        self.texts[const] = text
        self.bind(result, const)

    def _label(self, constant: Value) -> str:
        """How a derivation names a constant: its name, else its value, else its own derivation in brackets."""
        if constant.name:
            return constant.name
        if constant in self.texts:
            return f"({self.texts[constant]})"
        value = self.known[constant]
        return str(value).lower() if isinstance(value, bool) else str(value)

    def _all_known(self, *operands: Value) -> bool:
        return all(operand in self.known for operand in operands)

    def visit_Const(self, op: ops.Const) -> None:
        (result,) = op.results
        self.bind(result, self._const(op.value, result.type, op.provenance, result.name))

    def visit_Binary(self, op: ops.Binary) -> None:
        lhs, rhs = self.lookup(op.lhs), self.lookup(op.rhs)
        (result,) = op.results
        if self._all_known(lhs, rhs):
            value = Arithmetic.binary(op.op, self.known[lhs], self.known[rhs], lhs.type, result.type)
            if value is not None:
                left, right = self._label(lhs), self._label(rhs)
                sign = op.op.value
                text = f"{left} {sign} {right}" if not sign.isidentifier() else f"{ARITH_NAMES[op.op]}({left}, {right})"
                self._derived(result, value, text)
                return
        self.copy(op)

    def visit_Unary(self, op: ops.Unary) -> None:
        x = self.lookup(op.x)
        (result,) = op.results
        if self._all_known(x) and (value := Arithmetic.unary(op.op, self.known[x], result.type)) is not None:
            sign = {Arith.NEG: "-", Arith.NOT: "!", Arith.INVERT: "~"}[op.op]
            self._derived(result, value, f"{sign}{self._label(x)}")
            return
        self.copy(op)

    def visit_Cast(self, op: ops.Cast) -> None:
        x = self.lookup(op.x)
        (result,) = op.results
        if self._all_known(x) and (value := Arithmetic.cast(self.known[x], op.kind, result.type)) is not None:
            if self.provenance[x].kind is ProvenanceKind.LITERAL:
                self.bind(result, self._const(value, result.type, Provenance.literal()))
            else:
                self._derived(result, value, f"{result.type}({self._label(x)})")
            return
        self.copy(op)

    def visit_Select(self, op: ops.Select) -> None:
        cond = self.lookup(op.cond)
        if self._all_known(cond):
            self.bind(op.results[0], self.lookup(op.then if self.known[cond] else op.other))
            return
        self.copy(op)

    # names to values

    def visit_LocalGet(self, op: ops.LocalGet) -> None:
        if (found := self.names.get(op.name)) is None:
            raise Refusal(
                f"local `{op.name}`",
                "is read where an assignment does not reach it on every path (a loop or a branch that sets it may not "
                "run); instead assign it before the loop or the branch",
                op.span,
            )
        self.bind(op.results[0], found)

    def visit_LocalSet(self, op: ops.LocalSet) -> None:
        if op.name in self.pins and not self.in_function:
            raise CaptureError(
                op.span,
                f"`Const` parameter `{op.name}` is stored here, but a constant has one value on every target; "
                f"instead copy it into a local before the store (`{op.name}_copy = {op.name}`), or drop `Const` "
                "from the parameter",
            )
        value = self.lookup(op.value)
        if value in self.known and value.name is None:
            named = self._const(self.known[value], value.type, self.provenance[value], _identifier(op.name))
            if value in self.texts:
                self.texts[named] = self.texts[value]
            value = named
        elif value.name is None:
            self.hints.setdefault(value.id, _identifier(op.name))
        self.names[op.name] = value

    # regions

    def visit(self, op: Op) -> None:
        """Visit `op`, unless a raise before it already ended its region: what follows it never runs."""
        if not self._ended():
            super().visit(op)

    def _ended(self) -> bool:
        """Whether the region being built already ends in an operation that leaves it."""
        built = self.builder.current
        return bool(built) and built[-1].ends_region

    def _arm(self, region: Region, exposed: list[str]) -> tuple[Region, tuple[Value, ...] | None]:
        """An `if` arm, ending in the values of its own yield and of the exposed names; its other names stay its own.
        An arm that ends in a raise yields nothing, and its values are None."""
        saved = dict(self.names)
        existing: tuple[Value, ...] = ()
        extra: tuple[Value, ...] | None = None
        with self.builder.region() as scope:
            for inner in region.ops:
                if isinstance(inner, ops.Yield):
                    existing = tuple(map(self.lookup, inner.values))
                else:
                    self.visit(inner)
            if not self._ended():
                extra = tuple(self.names[name] for name in exposed)
                if existing or extra:
                    self.builder.yield_(*existing, *extra)
        self.names = saved
        return scope.region, extra

    def visit_If(self, op: ops.If) -> None:
        cond = self.lookup(op.cond)
        if self._all_known(cond):
            self._inline(op, cond)
            return
        before = set(self.names)
        flowing = [definite(arm) for arm in (op.then, op.orelse) if not diverges(arm)]
        both = set.intersection(*flowing) if flowing else set()
        exposed = [n for n in assigned(op.then, op.orelse) if n in before or n in both]
        then, then_values = self._arm(op.then, exposed)
        orelse, else_values = self._arm(op.orelse, exposed)
        values = then_values if then_values is not None else else_values
        old = tuple(self.fresh(r) for r in op.results)
        new = (
            ()
            if values is None
            else tuple(self.builder.value(value.type, name) for name, value in zip(exposed, values, strict=True))
        )
        for was, now in zip(op.results, old, strict=True):
            self.bind(was, now)
        self.builder.emit(ops.If(cond, then, orelse, results=(*old, *new), span=op.span, attrs=op.attrs))
        self.names.update(zip(exposed, new, strict=False))

    def _inline(self, op: ops.If, cond: Value) -> None:
        """An `if` on a constant: the taken arm stands in its place, its names flow on, the other arm is gone."""
        taken = bool(self.known[cond])
        results: tuple[Value, ...] = ()
        for inner in (op.then if taken else op.orelse).ops:
            if isinstance(inner, ops.Yield):
                results = tuple(map(self.lookup, inner.values))
            else:
                self.visit(inner)
        for was, now in zip(op.results, results, strict=not self._ended()):
            self.bind(was, now)
        why = f"{self._label(cond)} is {str(taken).lower()}, so only the {'then' if taken else 'else'} arm stays"
        self.decisions.append(Decision("constants", "folded an `if` on a constant", why, op.span))

    def _empty(self, start: Value, stop: Value, step: Value) -> bool:
        """Whether a loop of constant bounds runs no pass."""
        if not self._all_known(start, stop, step):
            return False
        first, last, by = (self.known[v] for v in (start, stop, step))
        if not all(isinstance(bound, int) for bound in (first, last, by)):
            return False
        return int(by) != 0 and len(range(int(first), int(last), int(by))) == 0

    def visit_For(self, op: ops.For) -> None:
        start, stop, step = self.lookup(op.start), self.lookup(op.stop), self.lookup(op.step)
        inits = tuple(map(self.lookup, op.inits))
        if self._empty(start, stop, step):
            for was, init in zip(op.results, inits, strict=True):
                self.bind(was, init)
            self.decisions.append(
                Decision(
                    "constants", "dropped a loop of no passes", f"{self._label(start)} to {self._label(stop)}", op.span
                )
            )
            return
        carried = [n for n in assigned(op.body) if n in self.names]
        if carried and op.level.distributed:
            raise Refusal(
                f"{op.level} loop",
                f"stores {', '.join(f'`{n}`' for n in carried)}, which a loop over {op.level} cannot carry between "
                "passes: each pass runs on its own thread; instead keep the value in memory, or loop serially",
                op.span,
            )
        before = dict(self.names)
        index, *old_carried = op.body.args
        new_index = self.fresh(index)
        self.bind(index, new_index)
        old = tuple(self.fresh(a) for a in old_carried)
        for was, now in zip(old_carried, old, strict=True):
            self.bind(was, now)
        named = tuple(self.builder.value(before[n].type, n) for n in carried)
        self.names.update(zip(carried, named, strict=True))
        index_names = [value for key, value in op.attrs if key == "index" and isinstance(value, str)]
        self.names.update({name: new_index for name in index_names})
        with self.builder.region((new_index, *old, *named)) as scope:
            existing: tuple[Value, ...] = ()
            for inner in op.body.ops:
                if isinstance(inner, ops.Yield):
                    existing = tuple(map(self.lookup, inner.values))
                else:
                    self.visit(inner)
            values = (*existing, *(self.names[n] for n in carried))
            if values and not self._ended():
                self.builder.yield_(*values)
        self.names = before
        results_old = tuple(self.fresh(r) for r in op.results)
        for was, now in zip(op.results, results_old, strict=True):
            self.bind(was, now)
        results_new = tuple(self.builder.value(before[n].type, n) for n in carried)
        self.builder.emit(
            ops.For(
                op.level,
                start,
                stop,
                step,
                (*inits, *(before[n] for n in carried)),
                scope.region,
                results=(*results_old, *results_new),
                span=op.span,
                attrs=op.attrs,
            )
        )
        self.names.update(zip(carried, results_new, strict=True))

    def visit_While(self, op: ops.While) -> None:
        inits = tuple(map(self.lookup, op.inits))
        before = dict(self.names)
        carried = [n for n in assigned(op.cond, op.body) if n in before]
        start = tuple(before[n] for n in carried)
        cond = self._loop_region(op.cond, carried, before, ops.Condition)
        body = self._loop_region(op.body, carried, before, ops.Yield)
        self.names = before
        results_old = tuple(self.fresh(r) for r in op.results)
        for was, now in zip(op.results, results_old, strict=True):
            self.bind(was, now)
        results_new = tuple(self.builder.value(before[n].type, n) for n in carried)
        self.builder.emit(
            ops.While((*inits, *start), cond, body, results=(*results_old, *results_new), span=op.span, attrs=op.attrs)
        )
        self.names.update(zip(carried, results_new, strict=True))

    def _loop_region(
        self, region: Region, carried: list[str], before: dict[str, Value], terminator: type[ops.Condition | ops.Yield]
    ) -> Region:
        """The `cond` or `body` of a `while` with its carried names as arguments, ending in `terminator`."""
        old = tuple(self.fresh(a) for a in region.args)
        for was, now in zip(region.args, old, strict=True):
            self.bind(was, now)
        named = tuple(self.builder.value(before[n].type, n) for n in carried)
        self.names = dict(before)
        self.names.update(zip(carried, named, strict=True))
        with self.builder.region((*old, *named)) as scope:
            ending: ops.Op | None = None
            for inner in region.ops:
                if isinstance(inner, ops.Condition | ops.Yield):
                    ending = inner
                else:
                    self.visit(inner)
            values = (*(self.lookup(v) for v in getattr(ending, "values", ())), *(self.names[n] for n in carried))
            if terminator is ops.Condition:
                assert isinstance(ending, ops.Condition), "the cond region of a `while` ends in `condition`"
                self.builder.emit(ops.Condition(self.lookup(ending.pred), values))
            elif values and not self._ended():
                self.builder.yield_(*values)
        return scope.region


def fold(kernel: Kernel, context: Context) -> Kernel:
    """`kernel` with its constants folded and the branches on them taken: what a pass that mints constants reruns."""
    return ConstantsPass().run(kernel, context)
