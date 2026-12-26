import math
from collections.abc import Collection, Mapping
from dataclasses import replace

from ....compiler.dtypes import BF16, F16, F32
from ....compiler.ir import Fn
from ....compiler.ir import Op as Arith
from ....errors import CaptureError
from .. import ops
from ..arithmetic import Arithmetic
from ..builder import Builder, Rewriter
from ..context import Context, Pass, Refusal
from ..ops import ARITH_NAMES, Op, argument_constants
from ..regions import Decision, Kernel, Launch, Region, defs, max_id, remap_region, walk, without_unread
from ..types import TileType, Type, element, is_integral, with_dtype
from ..values import ConstValue, Ids, Provenance, ProvenanceKind, Value

ELEMENTWISE = (ops.Unary, ops.Binary, ops.Math, ops.Select, ops.Cast, ops.Intrinsic)
POWERS = frozenset({"pow", "powi", "pown"})
_PURE = (ops.Binary, ops.Unary, ops.Select, ops.Cast, ops.Const)


def _identifier(name: str) -> str:
    """A value's name as the text prints it: letters, digits and underscores (a struct field `spans.starts` is
    `spans_starts`). The provenance of an argument keeps the dotted name."""
    return "".join(c if c.isalnum() or c == "_" else "_" for c in name)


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
    """The integer entry arguments that reach a place where a constant pays, by the name of that place."""
    table = defs(kernel)
    places = [(op.step, "a loop step") for op in walk(kernel.body) if isinstance(op, ops.For)]
    places += [(extent, "the block's threads") for extent in kernel.launch.block]
    places += [
        (op.args[1], "an exponent")
        for op in walk(kernel.body)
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
                if value in kernel.params and is_integral(value.type) and value.name:
                    found.setdefault(value.name, place)
            elif isinstance(definition, _PURE):
                pending.extend(definition.operands())
    return found


class ConstantsPass(Pass):
    """Single assignment, folded constants and their provenance."""

    def __init__(self, values: Mapping[str, ConstValue] | None = None, pins: Collection[str] = ()) -> None:
        self.values = dict(values or {})
        self.pins = frozenset(pins)

    def run(self, kernel: Kernel, context: Context) -> Kernel:
        if missing := sorted(self.pins - self.values.keys()):
            raise Refusal(
                f"argument `{missing[0]}`", "is keyed as a constant, but the launch supplies no value for it", None
            )
        keyed = {name: "it is keyed as a constant" for name in sorted(self.pins)}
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
        self.decisions: list[Decision] = []
        self.hints: dict[int, str] = {}
        self._reset()

    def _reset(self) -> None:
        """The state of one kernel's body."""
        self.names: dict[str, Value] = {}
        self.known: dict[Value, ConstValue] = {}
        self.widened: set[Value] = set()
        self.provenance: dict[Value, Provenance] = {}
        self.texts: dict[Value, str] = {}
        self.interned: dict[tuple[type, str, Type, Provenance, str | None], Value] = {}
        self.numbers: dict[Value, Value] = {}
        self.constants: list[ops.Const] = []

    def run(self, kernel: Kernel) -> Kernel:
        self.kernel = kernel
        self.env = {}
        self.builder = Builder(Ids(max_id(kernel) + 1))
        self.decisions = []
        self.hints = {}
        self._reset()
        runtime = self._key(kernel)
        body = self._body(kernel.body)
        launch = Launch(tuple(map(self.lookup, kernel.launch.grid)), tuple(map(self.lookup, kernel.launch.block)))
        body = self._with_constants(body, (*launch.grid, *launch.block))
        done = replace(
            kernel,
            params=runtime,
            launch=launch,
            body=body,
            decisions=(*kernel.decisions, *self.decisions),
        )
        return self._named(done)

    def _key(self, kernel: Kernel) -> tuple[Value, ...]:
        """Bind each keyed argument to a constant, and return the parameters that stay runtime values.

        A keyed extent of a tensor is a constant too, and the launch still passes it with its tensor."""
        folded = {_identifier(name): value for name, value in argument_constants(kernel).items()}
        extents = {
            f"{each.name}_n{axis}": (f"{each.name}.shape[{axis}]", extent)
            for each in self.context.facts
            for axis, extent in each.extents
        }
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
                if name in extents:
                    source, extent = extents[name]
                    self.bind(param, self._const(extent, param.type, Provenance.derived(source)))
                continue
            self.bind(param, self._const(value, param.type, Provenance.argument(name), _identifier(name)))
            reason = f"keyed by value, so it leaves the entry signature: {why}"
            self.decisions.append(Decision("constants", f"argument {name} = {value}", reason))
        return tuple(runtime)

    def _body(self, region: Region) -> Region:
        """A body rewritten, without the tiles of one lane that only their numbers' readers read."""
        return without_unread(self.rewrite_region(region), set(), may_go=lambda op: op.results[0] in self.numbers)

    def _hold(self, op: Op, number: Value) -> None:
        """Define the result of `op`, a tile of one lane, as a tile of `number`, which its readers take."""
        self.builder.emit(ops.Fill(number, results=op.results, span=op.span))
        self.numbers[op.results[0]] = number

    def copy(self, op: Op) -> None:
        """`op` over the values that stand for its operands: for tiles of one lane, their numbers."""
        operands = tuple(map(self.lookup, op.operands()))
        tiles = [value for value in operands if isinstance(value.type, TileType)]
        if not (isinstance(op, ELEMENTWISE) and len(op.results) == 1 and tiles and self.numbers.keys() >= {*tiles}):
            super().copy(op)
            return
        number = self.builder.value(element(op.results[0].type), op.results[0].name)
        mapped = op.map_operands(lambda value: self.numbers.get(self.lookup(value), self.lookup(value)))
        self.builder.emit(replace(mapped, results=(number,)))
        self._hold(op, number)

    def visit_TileReduce(self, op: ops.TileReduce) -> None:
        """A fold of a whole row that keeps its axis gives one number."""
        x, result = self.lookup(op.x), op.results[0]
        if not op.keepdims or op.acc is not None or not isinstance(x.type, TileType) or len(x.type.shape) > 1:
            self.copy(op)
            return
        number = self.builder.value(element(result.type), result.name)
        self.builder.emit(replace(op, x=x, keepdims=False, results=(number,)))
        self._hold(op, number)

    def visit_Broadcast(self, op: ops.Broadcast) -> None:
        """A tile of one lane stretched over a wider one fills it with its number."""
        if (number := self.numbers.get(self.lookup(op.x))) is None:
            self.copy(op)
            return
        self.builder.emit(ops.Fill(number, results=op.results, span=op.span))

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
        )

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
        if op.op is Arith.DIV and rhs in self.known and (quotient := self._divided(lhs, rhs)) is not None:
            self.bind(result, quotient)
            return
        self.copy(op)

    def _divided(self, x: Value, divisor: Value) -> Value | None:
        """The half `x` over a constant as the f32 product with the reciprocal, rounded once.

        It has the bits of the division, and serves an f16 widened to f32 over a constant an f16 holds too. None for any
        other quotient, and where the reciprocal is a half itself, which every compiler multiplies by. Apple's compiler
        multiplies by a rounded half reciprocal instead, and narrows an f32 division to that
        (docs/upstream/apple-half-constant-division)."""
        dtype = element(x.type)
        half = F16 if x in self.widened else dtype
        if half not in (F16, BF16) or not math.isfinite(value := float(self.known[divisor])):
            return None
        held = Arithmetic.nearest(half, value)
        if (
            held in (0, math.inf, -math.inf)
            or (dtype == F32 and held != value)
            or (parts := Arithmetic.reciprocal(half, held)) is None
            or Arithmetic.nearest(half, parts[0]) == parts[0]
        ):
            return None
        first, rest = parts
        text, wide = f"1 / {self._label(divisor)}", self.builder.cast(x, with_dtype(x.type, F32)) if dtype != F32 else x
        scale = self._const(first, F32, Provenance.derived(text))
        if rest:
            tail = self.builder.mul(wide, self._const(rest, F32, Provenance.derived(f"{text} - {first}")))
            product = self.builder.math(Fn.FMA, wide, scale, tail)
        else:
            product = self.builder.mul(wide, scale)
        return product if dtype == F32 else self.builder.cast(product, x.type)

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
        if element(x.type) == F16 and element(result.type) == F32:
            self.widened.add(self.lookup(result))

    def visit_Select(self, op: ops.Select) -> None:
        cond = self.lookup(op.cond)
        if self._all_known(cond):
            self.bind(op.results[0], self.lookup(op.then if self.known[cond] else op.other))
            return
        self.copy(op)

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
        if op.name in self.pins:
            raise CaptureError(
                op.span,
                f"parameter `{op.name}` is keyed as a constant and stored here, but a constant has one value on "
                f"every target; instead copy it into a local before the store (`{op.name}_copy = {op.name}`)",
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
        extra: tuple[Value, ...] | None = None
        with self.builder.region() as scope:
            existing = self._opened(region)
            if not self._ended():
                extra = tuple(self.names[name] for name in exposed)
                if existing or extra:
                    self.builder.yield_(*existing, *extra)
        self.names = saved
        return scope.region, extra

    def _opened(self, region: Region) -> tuple[Value, ...]:
        """Rewrite the operations of a region where the builder is, and return the values of its `Yield`."""
        passed: tuple[Value, ...] = ()
        for inner in region.ops:
            if isinstance(inner, ops.Yield):
                passed = tuple(map(self.lookup, inner.values))
            else:
                self.visit(inner)
        return passed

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
        old = self.renewed(op.results)
        new = (
            ()
            if values is None
            else tuple(self.builder.value(value.type, name) for name, value in zip(exposed, values, strict=True))
        )
        self.builder.emit(ops.If(cond, then, orelse, results=(*old, *new), span=op.span, attrs=op.attrs))
        self.names.update(zip(exposed, new, strict=False))

    def _inline(self, op: ops.If, cond: Value) -> None:
        """An `if` on a constant: the taken arm stands in its place, its names flow on, the other arm is gone."""
        taken = bool(self.known[cond])
        results = self._opened(op.then if taken else op.orelse)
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
        old = self.renewed(old_carried)
        named = tuple(self.builder.value(before[n].type, n) for n in carried)
        self.names.update(zip(carried, named, strict=True))
        index_names = [value for key, value in op.attrs if key == "index" and isinstance(value, str)]
        self.names.update({name: new_index for name in index_names})
        with self.builder.region((new_index, *old, *named)) as scope:
            values = (*self._opened(op.body), *(self.names[n] for n in carried))
            if values and not self._ended():
                self.builder.yield_(*values)
        self.names = before
        results_old = self.renewed(op.results)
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
        results_old = self.renewed(op.results)
        results_new = tuple(self.builder.value(before[n].type, n) for n in carried)
        self.builder.emit(
            ops.While((*inits, *start), cond, body, results=(*results_old, *results_new), span=op.span, attrs=op.attrs)
        )
        self.names.update(zip(carried, results_new, strict=True))

    def _loop_region(
        self, region: Region, carried: list[str], before: dict[str, Value], terminator: type[ops.Condition | ops.Yield]
    ) -> Region:
        """The `cond` or `body` of a `while` with its carried names as arguments, ending in `terminator`."""
        old = self.renewed(region.args)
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
