import ast
import operator
from abc import abstractmethod
from collections.abc import Collection, Sequence
from dataclasses import replace
from typing import TypeIs

from ...errors import CaptureError, Span
from ...frontend.memory import Space
from ..binding import walked
from ..dtypes import PY_INT, U1, Dtype, is_sketch_type
from ..exceptions import LocalType, NeedsConstant
from ..ir import Assign, Const, Expr, Fill, Op, Param, Stmt, TileAssign, TileType, Var
from ..source import Module, foldable
from ..syntax import spelled
from .names import Names, dotted
from .operators import zero_const
from .scope import retype
from .values import WHAT, Absent, Binding, FunctionVal, OperationVal, Seq, StructVal, TensorVal

UNROLL_LIMIT = 256


COMPARES: dict[type[ast.cmpop], Op] = {
    ast.Lt: Op.LT,
    ast.LtE: Op.LE,
    ast.Gt: Op.GT,
    ast.GtE: Op.GE,
    ast.Eq: Op.EQ,
    ast.NotEq: Op.NE,
}


def names_none(node: ast.expr | None) -> bool:
    return isinstance(node, ast.Constant) and node.value is None


def yielded_in(fn: ast.FunctionDef) -> bool:
    """Whether a function is a generator: it holds a `yield` or a `yield from`."""
    return any(isinstance(n, ast.Yield | ast.YieldFrom) for n in walked(fn))


class Sequences(Names):
    """The tuples, ranges and comprehensions that a kernel fixes when it is captured."""

    @abstractmethod
    def store(self, target: ast.Subscript, value: Expr, node: ast.AST, spelled: ast.expr | None = None) -> None: ...

    def identity(self, node: ast.Compare) -> Const:
        """Fold `x is None` or `x is not None`: capture knows whether the call passed the operand."""
        tested = [side for side in (node.left, node.comparators[0]) if not names_none(side)]
        if len(tested) == 2:
            raise self.error(node, f"`{ast.unparse(node)}` tests identity, which a kernel has for None alone: use `==`")
        absent = not tested or isinstance(self.binding(tested[0]), Absent)
        return Const(U1, absent == isinstance(node.ops[0], ast.Is), span=self.module.span(node))

    def snapshot(self, node: ast.expr) -> Binding:
        """An element of a sequence, evaluated once: a variable or an expression goes into a fresh local."""
        value = self.element(node)
        if isinstance(value, FunctionVal | OperationVal):
            raise self.error(node, "a local function cannot be stored in a sequence: call it where it is defined")
        if isinstance(value, Expr) and not isinstance(value, Const):
            name = self.fresh("_element")
            self.assign_name(name, value, node, self.module.span(node))
            return self.env[name]
        return self.settled(value, self.module.span(node))

    def settled(self, value: Binding, span: Span, names: Collection[str] | None = None) -> Binding:
        """`value` with a copy of each local that its name, or one of `names`, binds again later."""
        if isinstance(value, Seq):
            return self.settled_sequence(value, span, names)
        if not isinstance(value, Var) or (owner := self.owners.get(value.name)) is None:
            return value
        if names is not None and owner not in names:
            return value
        kept, tiled = Var(value.type, self.fresh(f"{owner}_kept"), span=span), isinstance(value.type, TileType)
        (self.tiles if tiled else self.locals)[kept.name] = kept
        self.out.append((TileAssign if tiled else Assign)(kept, value, span=span))
        return kept

    def settled_sequence(self, value: Seq, span: Span, names: Collection[str] | None = None) -> Seq:
        items = tuple(self.settled(item, span, names) for item in value.items)
        return value if all(map(operator.is_, items, value.items, strict=True)) else Seq(items, value.name)

    def holds(self, binding: Binding | None, name: str) -> TypeIs[Seq]:
        """Whether `name` holds a register sequence in locals of its own, which binding it again assigns."""
        return (
            isinstance(binding, Seq)
            and bool(binding.items)
            and all(isinstance(item, Var) and self.owners.get(item.name) == name for item in binding.items)
        )

    def sequence_elements(self, elements: Sequence[ast.expr]) -> tuple[Binding, ...]:
        values: list[Binding] = []
        for element in elements:
            if isinstance(element, ast.Starred):
                value = self.binding(element.value)
                if not isinstance(value, Seq):
                    raise self.error(element, "a starred register sequence element must be a register sequence")
                values.extend(self.settled(item, self.module.span(element)) for item in value.items)
            else:
                values.append(self.snapshot(element))
        return tuple(values)

    def visit_List(self, node: ast.List) -> Seq:
        return Seq(self.sequence_elements(node.elts), "list")

    def visit_Tuple(self, node: ast.Tuple) -> Seq:
        return Seq(self.sequence_elements(node.elts), "tuple")

    def sequence_length(self, node: ast.AST, name: str = "list", *bounds: Expr) -> CaptureError:
        """The refusal for a sequence of runtime length, with the arguments in `bounds` a launch can key."""
        error = self.error(
            node,
            f"a {name} needs a length known at capture, got the runtime length from `{ast.unparse(node)}`: "
            "use a Vector, a generator (`sum(... for ...)`) or an int argument as the length; "
            "for a result as long as an argument, return an array, as `out = empty(x.shape[0], dtype=T.f32)`",
        )
        entries = tuple(dict.fromkeys(entry for bound in bounds for entry in self.entry_params(bound)))
        return NeedsConstant(error, entries) if entries else error

    def fixed_layout(self, node: ast.AST, name: str) -> None:
        raise self.error(node, f"a {name} has no fixed layout in registers: use a tuple, a Vector or a generator")

    def visit_Set(self, node: ast.Set | ast.SetComp | ast.Call) -> None:
        self.fixed_layout(node, "set")

    def visit_Dict(self, node: ast.Dict | ast.DictComp | ast.Call) -> None:
        self.fixed_layout(node, "dict")

    visit_SetComp = call_set = call_frozenset = visit_Set

    visit_DictComp = call_dict = visit_Dict

    def visit_GeneratorExp(self, node: ast.GeneratorExp) -> None:
        raise self.error(node, "a generator expression is consumed by sum, min, max, any or all")

    def sequence_index(self, sequence: Seq, node: ast.Subscript) -> Binding:
        index = node.slice
        if isinstance(index, ast.Slice):
            parts = [
                None if part is None else self.const_value(part, "a sequence slice")
                for part in (index.lower, index.upper, index.step)
            ]
            if any(part is not None and not isinstance(part, int) for part in parts):
                raise self.error(index, "a register sequence slice needs integer constants")
            lo, hi, step = (None if part is None else int(part) for part in parts)
            if step == 0:
                raise self.error(index, "a register sequence slice step must not be zero")
            return Seq(sequence.items[slice(lo, hi, step)], sequence.name)
        value = self.expr(index)
        if not isinstance(value, Const):
            raise self.error(
                index,
                "a register sequence is indexed by a capture-time constant, "
                f"got the runtime value `{ast.unparse(index)}`: "
                "iterate it (`for i, x in enumerate(xs)`) or use a Vector",
            )
        if not isinstance(value.value, int):
            raise self.error(index, "a register sequence index must be an integer")
        try:
            return sequence.items[value.value]
        except IndexError:
            raise self.error(
                index, f"register sequence index {value.value} is out of range for length {len(sequence.items)}"
            ) from None

    def known_constant(self, node: ast.expr) -> bool:
        """A side-effect-free eligibility check; evaluating an ineligible iterable must emit nothing."""
        match node:
            case ast.Constant():
                return True
            case ast.Name(id=name):
                return isinstance(self.env.get(name), Const)
            case ast.UnaryOp(operand=operand):
                return self.known_constant(operand)
            case ast.BinOp(left=left, right=right):
                return self.known_constant(left) and self.known_constant(right)
            case ast.Attribute(value=ast.Name(id="target")):
                return True
            case ast.Attribute(value=ast.Name(id=name), attr=attr):
                owner = self.env.get(name)
                return isinstance(owner, StructVal) and isinstance(owner.fields.get(attr), Const)
            case ast.Call(func=func, args=args, keywords=[]):
                if dotted(func) == "len" and len(args) == 1:
                    return self.sequence_candidate(args[0])
                if isinstance(func, ast.Name) and (found := self.module.lookup(func.id)):
                    return (
                        isinstance(found[1], ast.FunctionDef)
                        and foldable(found[1])
                        and all(self.known_constant(a) for a in args)
                    )
                return is_sketch_type(self.module.sketch(func)) and all(self.known_constant(a) for a in args)
        return False

    def sequence_candidate(self, node: ast.expr, *, ranges: bool = False) -> bool:
        match node:
            case ast.Name(id=name) if name not in self.env:
                written = self.module.constants.get(name) or self.module.imported_constant(name)
                return isinstance(written, ast.Tuple)
            case ast.Name(id=name):
                return isinstance(self.env.get(name), Seq)
            case ast.List() | ast.Tuple() | ast.ListComp():
                return True
            case ast.Attribute(attr="shape", value=ast.Name(id=name)):
                return name in self.env
            case ast.Subscript(value=ast.Attribute(attr="shape"), slice=index):
                return isinstance(index, ast.Slice)
            case ast.Subscript(value=value):
                return self.sequence_candidate(value, ranges=ranges)
            case ast.BinOp(left=left, right=right):
                return self.sequence_candidate(left, ranges=ranges) or self.sequence_candidate(right, ranges=ranges)
            case ast.Call(func=ast.Name(id="range"), args=args, keywords=[]):
                return ranges and all(self.known_constant(a) for a in args)
            case ast.Call(func=ast.Name(id=name), args=args) if name in ("zip", "enumerate", "reversed"):
                count = 1 if name == "enumerate" else len(args)
                iterables = args[:count]
                return (
                    all(self.sequence_candidate(a, ranges=True) for a in iterables)
                    and (ranges or any(self.sequence_candidate(a) for a in iterables))
                    and (
                        name != "enumerate"
                        or (
                            all(self.known_constant(a) for a in args[1:])
                            and all(k.value is not None and self.known_constant(k.value) for k in node.keywords)
                        )
                    )
                )
        return False

    def compile_sequence(self, node: ast.expr, name: str = "list") -> Seq:
        if isinstance(node, ast.Call) and dotted(node.func) == "range":
            first, last, step = self.range_bounds(node)
            if not isinstance(first, Const) or not isinstance(last, Const):
                raise self.sequence_length(node, name, first, last)
            values = range(int(first.value), int(last.value), step)
            if len(values) > UNROLL_LIMIT:
                raise self.error(
                    node,
                    f"unrolling `{ast.unparse(node)}` would emit {len(values)} copies; "
                    f"use a loop or a generator (the cap is {UNROLL_LIMIT})",
                )
            return Seq(tuple(Const(first.type, each, span=self.module.span(node)) for each in values), name)
        called = isinstance(node, ast.Call) and self.generator_of(node) is None
        if not (called or self.sequence_candidate(node, ranges=True)):
            raise self.sequence_length(node, name)
        value = self.binding(node)
        if not isinstance(value, Seq):
            raise self.sequence_length(node, name)
        return value

    def call_len(self, node: ast.Call) -> Expr:
        """A tensor's length is its first extent, `x.shape[0]`, and a register sequence's is its item count."""
        args = self.arguments(node, ("sequence",))
        value = self.based(args["sequence"])
        if isinstance(value, TensorVal):
            return self.expr(spelled(f"{ast.unparse(args['sequence'])}.shape[0]", node))
        if not isinstance(value, Seq):
            raise self.error(node, "`len` needs a tensor or a register sequence")
        return Const(PY_INT, len(value.items), span=self.module.span(node))

    def visit_ListComp(self, node: ast.ListComp) -> Seq:
        return self.comprehension(node, "list")

    def comprehension(self, node: ast.ListComp | ast.GeneratorExp, name: str) -> Seq:
        outer = self.compile_sequence(node.generators[0].iter, name)
        names = {n.id for clause in node.generators for n in ast.walk(clause.target) if isinstance(n, ast.Name)}
        saved = {key: self.env.get(key) for key in names}
        weak = {key: self.weak.get(key) for key in names}
        shadowed = {key: self.maybe_unbound.pop(key) for key in names if key in self.maybe_unbound}
        for key in names:
            self.env.pop(key, None)
            self.weak.pop(key, None)
        try:
            values = self.comprehension_items(node, name, 0, outer)
        finally:
            for key, value in saved.items():
                if value is None:
                    self.env.pop(key, None)
                else:
                    self.env[key] = value
                self.weak.pop(key, None)
                if (previous := weak[key]) is not None:
                    self.weak[key] = previous
            self.maybe_unbound.update(shadowed)
        return Seq(values, name)

    def comprehension_items(
        self, node: ast.ListComp | ast.GeneratorExp, name: str, level: int, outer: Seq
    ) -> tuple[Binding, ...]:
        if level == len(node.generators):
            return self.sequence_elements([node.elt])
        clause = node.generators[level]
        if clause.is_async:
            raise self.error(clause, "async comprehensions are not supported")
        sequence = outer if level == 0 else self.compile_sequence(clause.iter, name)
        values: list[Binding] = []
        for item in sequence.items:
            self.unpack(clause.target, item, clause.target, unrolled=True)
            accepted = True
            for condition in clause.ifs:
                value = self.condition(condition)
                if not isinstance(value, Const):
                    raise self.sequence_length(condition, name)
                if not value.value:
                    accepted = False
                    break
            if accepted:
                values.extend(self.comprehension_items(node, name, level + 1, outer))
        return tuple(values)

    def call_enumerate(self, node: ast.Call) -> Seq:
        args = self.arguments(node, ("iterable",), ("start",))
        sequence = self.compile_sequence(args["iterable"])
        start = self.expr(args["start"]) if "start" in args else Const(PY_INT, 0, span=self.module.span(node))
        if not isinstance(start, Const):
            raise self.needs_constant(args["start"], start, "an unrolled enumerate start")
        if not isinstance(start.value, int):
            raise self.error(node, "an enumerate start must be an integer")
        return Seq(
            tuple(
                Seq((Const(start.type, i, span=self.module.span(node)), value), "tuple")
                for i, value in enumerate(sequence.items, start.value)
            ),
            "tuple",
        )

    def call_reversed(self, node: ast.Call) -> Seq:
        args = self.arguments(node, ("sequence",))
        value = self.compile_sequence(args["sequence"])
        return Seq(value.items[::-1], value.name)

    def call_zip(self, node: ast.Call) -> Seq:
        self.zip_keywords(node)
        sequences = [self.compile_sequence(a).items for a in node.args]
        return Seq(tuple(Seq(tuple(items), "tuple") for items in zip(*sequences, strict=False)), "tuple")

    def zip_keywords(self, node: ast.Call) -> None:
        for keyword in node.keywords:
            if keyword.arg != "strict" or self.const_value(keyword.value, "zip strict") is not False:
                raise self.error(node, "kernel `zip` stops at the shortest iterable; only `strict=False` is supported")

    def visit_Compare(self, node: ast.Compare) -> Expr:
        """`a < b < c` is `a < b and b < c`, each operand evaluated once and only where those before it hold."""
        if any(isinstance(op, ast.Is | ast.IsNot) for op in node.ops[1:]):
            raise self.error(node, f"`{ast.unparse(node)}` chains `is`: test one operand, as `x is None`")
        if len(node.ops) == 1:
            return self._compare_once(node)
        first = self.hold(self.expr(node.left), node.left, "_operand")
        return self._chain(self.expr(first), tuple(zip(node.ops, node.comparators, strict=True)), node)

    def _compare_once(self, node: ast.Compare) -> Expr:
        """One comparison: of identity, of membership, or of two values."""
        if isinstance(node.ops[0], ast.Is | ast.IsNot):
            return self.identity(node)
        if isinstance(node.ops[0], ast.In | ast.NotIn):
            return self.membership(node)
        return self.binary(COMPARES[type(node.ops[0])], self.expr(node.left), self.expr(node.comparators[0]), node)

    def membership(self, node: ast.Compare) -> Expr:
        """`x in items` over a register sequence: `x` equals one of them, and `not in` none of them."""
        if not self.sequence_candidate(node.comparators[0]):
            raise self.error(
                node,
                f"`{ast.unparse(node)}` tests membership in a value that is not a register sequence: write the "
                "items as a tuple or a module tuple of constants",
            )
        inside = isinstance(node.ops[0], ast.In)
        left = self.expr(node.left)
        held = left if isinstance(left, Const | Param) else self.expr(self.hold(left, node.left, "_member"))
        compare, join = (Op.EQ, Op.LOR) if inside else (Op.NE, Op.LAND)
        result: Expr = Const(U1, not inside, span=self.module.span(node))
        for item in self.compile_sequence(node.comparators[0]).items:
            test = self.binary(compare, held, self.require_expr(item, node), node)
            result = self.binary(join, result, test, node)
        return result

    def _chain(self, left: Expr, pairs: tuple[tuple[ast.cmpop, ast.expr], ...], node: ast.Compare) -> Expr:
        """The comparisons of `left` with each operator and comparator, each in the arm of those before."""
        (op, comparator), rest = pairs[0], pairs[1:]
        if not rest:
            return self.binary(COMPARES[type(op)], left, self.expr(comparator), node)
        right = self.expr(self.hold(self.expr(comparator), comparator, "_operand"))
        test = self.binary(COMPARES[type(op)], left, right, node)
        return self._short_circuit(Op.LAND, test, lambda: self._chain(right, rest, node), node)

    def extent(self, node: ast.expr, what: str) -> int:
        """A tile extent: a compile-time integer above zero, since an empty tile holds no element."""
        size = int(self.const_value(node, what))
        if size <= 0:
            raise self.error(node, f"{what} must be positive, got {size}; an empty tile holds no element")
        return size

    def named_allocation(self, value: Binding | None, name: str) -> Binding | None:
        """Name a block-shared array by the first variable bound to it, so a refusal names `tile`."""
        if isinstance(value, TensorVal) and value.ref.space is Space.SHARED:
            self.shared_first.setdefault(value.ref.path, name)
        return value

    def unpack(self, target: ast.expr, value: Binding, node: ast.AST, *, unrolled: bool = False) -> None:
        if isinstance(target, ast.Name):
            if target.id == "_":
                return
            if unrolled and isinstance(value, Const):
                self.env[target.id] = value
                self.maybe_unbound.pop(target.id, None)
                self.weak.pop(target.id, None)
            else:
                self.assign_name(target.id, self.named_allocation(value, target.id), node, self.module.span(node))
            return
        if isinstance(target, ast.Subscript) and isinstance(value, Expr) and not self.sequence_candidate(target.value):
            self.store(target, value, node)
            return
        if not isinstance(target, ast.Tuple | ast.List) or not isinstance(value, Seq):
            raise self.error(target, f"cannot unpack {WHAT.get(type(value), 'a value')} into `{ast.unparse(target)}`")
        stars = [i for i, element in enumerate(target.elts) if isinstance(element, ast.Starred)]
        size, wanted = len(value.items), len(target.elts)
        if len(stars) > 1 or (not stars and size != wanted) or (stars and size < wanted - 1):
            raise self.error(target, f"cannot unpack sequence of length {size} into target of length {wanted}")
        values = list(value.items)
        if stars:
            index = stars[0]
            stop = size - (wanted - index - 1)
            values[index:stop] = [Seq(tuple(values[index:stop]), "list")]
        for element, item in zip(target.elts, values, strict=True):
            self.unpack(element.value if isinstance(element, ast.Starred) else element, item, node, unrolled=unrolled)

    def literal_sequence_type(self, name: str, value: Seq, bound: Binding) -> Dtype | None:
        """The type a sequence of literals takes from the typed values that rebind it, or None.

        `sums = [0.0, 0.0]` before a loop that sets `sums = [fma(a, b, s) for s in sums]` holds the type of the
        products."""
        if name not in self.literal_sequences or not isinstance(bound, Seq) or len(bound.items) != len(value.items):
            return None
        found = [item.type for item in value.items if isinstance(item, Expr)]
        dtypes = [dtype for dtype in found if isinstance(dtype, Dtype) and not dtype.is_py]
        return dtypes[0] if len(dtypes) == len(value.items) and len(set(dtypes)) == 1 else None

    def literals_typed(self, name: str, value: Seq, news: Sequence[Expr], node: ast.AST, span: Span) -> Seq:
        """A sequence of literals alone in the type its later rebinding gave it, and noted while none has."""
        if len(news) != len(value.items) or not all(isinstance(e.type, Dtype) and e.type.is_py for e in news):
            return value
        if (dtype := self.local_types.get(span)) is None:
            self.literal_sequences[name] = span
            return value
        return Seq(tuple(self.coerce(item, dtype, node) for item in news), value.name)

    def retype(self, name: str, current: Var, dtype: Dtype, node: ast.AST) -> Var | None:
        """The literal local `name` meeting its first typed value, of `dtype`, retyped where it was set."""
        weak = self.weak.get(name)
        if weak is None or dtype.is_py or self.arith.common(current.dtype, dtype) != dtype:
            return None
        dtype = self.holding(name, dtype)
        if weak.read or any(out is done for out, _ in weak.sites for done in self.closed):
            if current.span in self.local_types:
                used = f"`{name}` was used as a plain {current.type} before it met {dtype}"
                raise self.error(node, f"{used}; give it a type: `{name}: {dtype} = ...`")
            raise LocalType(current.span, dtype)
        held = replace(current.type, dtype=dtype) if isinstance(current.type, TileType) else dtype
        typed = Var(held, current.name, span=current.span)
        for out, index in weak.sites:
            out[index] = self.retyped(out[index], typed, dtype, node)
        self.locals[current.name] = self.env[name] = typed
        del self.weak[name]
        return typed

    def retyped(self, site: Stmt, typed: Var, dtype: Dtype, node: ast.AST) -> Stmt:
        """The statement that set a literal local, setting `typed` instead, its value as `dtype`."""
        match site:
            case TileAssign(value=Fill() as fill):
                filled = replace(fill, type=retype(fill.type, dtype), value=zero_const(dtype, site.span))
                return TileAssign(typed, filled, span=site.span)
            case Assign():
                return Assign(typed, self.coerce(site.value, dtype, node), span=site.span)
        return site

    def generator_of(self, call: ast.expr) -> tuple[Module, ast.FunctionDef, StructVal | None] | None:
        """The generator function (or struct method) that `call` calls, if it is one."""
        if not isinstance(call, ast.Call):
            return None
        func = call.func
        if isinstance(func, ast.Name) and func.id not in self.env and (found := self.module.lookup(func.id)):
            module, fn = found
            if isinstance(fn, ast.FunctionDef) and yielded_in(fn):
                return module, fn, None
        if isinstance(func, ast.Attribute) and (path := dotted(func.value)) and path.split(".")[0] in self.env:
            owner = self.binding(func.value)
            if isinstance(owner, StructVal) and func.attr in owner.definition.methods:
                method = owner.definition.methods[func.attr]
                if yielded_in(method):
                    return owner.definition.module, method, owner
        return None
