import ast
from collections.abc import Collection, Generator, Sequence
from contextlib import contextmanager

from ...constants import AS_WRITTEN
from ...errors import CaptureError, Span
from ...frontend.memory import Space
from ...frontend.records import storage_axes
from .. import loop_exits
from ..binding import walked
from ..bounds import unbounded_reason
from ..dtypes import I64, PY_INT, U1, Dtype
from ..exceptions import NeedsConstant
from ..flow import ItemLoop
from ..ir import (
    Assign,
    Atomic,
    Const,
    Dim,
    Expr,
    For,
    If,
    Intrinsic,
    Op,
    Select,
    SliceExpr,
    SliceType,
    Stmt,
    TileAssign,
    Unary,
    Var,
    While,
    is_elementwise,
)
from ..item_loops import ItemsLoop
from ..read_ahead import ReadAhead
from ..rows.loops import RowLoops
from ..source import Module
from ..space import nested
from ..syntax import assign_to, call_to, located, name_read, name_set, shape_of
from ..validity import children, walk
from ..views import root
from ..wellformed import runs_a_pass
from .names import dotted, whole_axes
from .sequences import names_none
from .statements import Statements
from .values import Auto, Consumer, Seq, StructVal, TensorVal


def terminates(statements: Sequence[ast.stmt]) -> bool:
    """Whether a `raise`, `return`, `break` or `continue` ends the block."""
    return any(isinstance(statement, ast.Raise | ast.Return | ast.Break | ast.Continue) for statement in statements)


class Loops(Statements):
    """The branches and loops of a kernel."""

    def block(self, nodes: Sequence[ast.stmt]) -> tuple[Stmt, ...]:
        done = self.open_block(nodes)
        self.closed.append(done)
        return tuple(done)

    def stmt_If(self, node: ast.If) -> None:
        cond = self.condition(node.test)
        if isinstance(cond, Const):
            for statement in node.body if cond.value else node.orelse:
                self.stmt(statement)
        else:
            self.branch_arms(node, cond)

    def branch_arms(self, node: ast.If, cond: Expr) -> None:
        """An `if` on one runtime value: a branch, with the names each path leaves unbound after it."""
        known, entry = set(self.env), dict(self.maybe_unbound)
        with self.under(cond):
            body = self.open_block(node.body)
        arms = [] if terminates(node.body) else [self.names_here()]
        self.maybe_unbound = {**entry, **{name: "branch" for name in set(self.env) - known}}
        with self.under(Unary(cond.type, Op.NOT, cond, span=cond.span)):
            orelse = self.open_block(node.orelse)
        if not terminates(node.orelse):
            arms.append(self.names_here())
        self.join_arms(known, arms, "branch")
        self.closed.extend((body, orelse))
        self.out.append(If(cond, tuple(body), tuple(orelse), span=self.module.span(node)))

    @contextmanager
    def loop_body(self, *, target: str | None = None, runs: bool = False) -> Generator[None]:
        """Capture the body of a runtime loop, which is captured once and runs once per pass."""
        known, entry = set(self.env), dict(self.maybe_unbound)
        self.loop_marks.append((len(self.around), len(self.out)))
        with self.scope("loop"):
            yield
        self.loop_marks.pop()
        if not runs:
            self.join_arms(known, [self.names_here(), (entry, known)], "loop")
        if target is not None:
            self.maybe_unbound[target] = "target"

    def join_arms(self, known: set[str], arms: Sequence[tuple[dict[str, str], set[str]]], kind: str) -> None:
        """Set the names unbound after a runtime branch, loop or `try`."""
        bound = set(self.env) - known
        unbound: dict[str, str] = {}
        for maybe, names in arms:
            unbound = {**dict.fromkeys(bound - names, kind), **maybe, **unbound}
        self.maybe_unbound = unbound

    def prove_bounded(self, node: ast.While) -> None:
        """Refuse a `while` loop whose source proves no bound, with the reason and the forms admitted."""
        integers = frozenset(
            name
            for name, value in self.env.items()
            if isinstance(value, Var) and isinstance(value.type, Dtype) and (value.type.is_int or value.type == PY_INT)
        )
        if (reason := unbounded_reason(node.test, node.body, integers)) is not None:
            raise self.error(
                node,
                f"`while` loop has no proven bound: {reason}; step an integer counter by one toward a bound the body "
                "keeps, or use `for i in range(...)` for a fixed count",
            )

    def stmt_While(self, node: ast.While) -> None:
        if node.orelse:
            self.loop_else(node)
        else:
            self.while_loop(node, None)

    def while_loop(self, node: ast.While, leave: str | None) -> None:
        """A `while` loop, whose test runs again at the end of each pass where a call in it needs statements."""
        self.prove_bounded(node)
        leaving = self.leaving(node, leave)
        source = node.body if leaving is None else leaving.body(node.body, node)
        test_source = node.test if leaving is None else leaving.test(node.test)
        span, before = self.module.span(node), len(self.out)
        test = self.condition(test_source)
        if len(self.out) == before:
            with self.under(test), self.loop_body():
                body = self.block(source)
            self.out.append(While(test, body, span=span))
            return
        flag = self.declare(self.fresh("while_test"), U1, node)
        self.out.append(Assign(flag, test, span=span))
        with self.collecting() as body:
            with self.under(flag), self.loop_body():
                for statement in source:
                    self.stmt(statement)
            self.out.append(Assign(flag, self.condition(test_source), span=span))
        self.closed.append(body)
        self.out.append(While(flag, tuple(body), span=span))

    def leaving(self, node: ast.For | ast.While, leave: str | None) -> loop_exits.Leaving | None:
        """The flags of a loop that a `break` or a `continue` leaves, or None; `leave` is a `for ... else`'s."""
        found = list(loop_exits.exits(node.body))
        if leave is not None:
            return loop_exits.Leaving(skip=self.fresh("_skip"), stop=leave, breaks=True)
        if not found:
            return None
        breaks = any(isinstance(exit_, ast.Break) for exit_ in found)
        stop = self.fresh("_leave")
        if breaks:
            self.assigned[stop] = 2
            self.synthetic([assign_to(stop, ast.Constant(False))], node)
        return loop_exits.Leaving(skip=self.fresh("_skip"), stop=stop, breaks=breaks)

    def stmt_Break(self, node: ast.Break) -> None:
        raise self.exit_outside(node, "break")

    def stmt_Continue(self, node: ast.Continue) -> None:
        raise self.exit_outside(node, "continue")

    def exit_outside(self, node: ast.stmt, word: str) -> CaptureError:
        """A `break` or `continue` that no loop rewrote."""
        return self.error(node, f"`{word}` outside a loop")

    def pass_loop(self, test: ast.expr, body: Sequence[ast.stmt], node: ast.For) -> None:
        """A `while` over a counter the loop holds, so its bound comes from the loop and no proof is read."""
        condition = self.condition(test)
        with self.under(condition), self.loop_body():
            statements = self.block(body)
        self.out.append(While(condition, statements, span=self.module.span(node)))

    def emit_yield(self, node: ast.Yield) -> None:
        """Bind the loop's names to the values of a `yield` and run the loop's body here."""
        consumer = self.consumer
        if consumer is None or node.value is None:
            raise self.error(node, "`yield` needs a value, and a `for` loop or `sum(...)` that iterates the generator")
        parts = node.value.elts if isinstance(node.value, ast.Tuple) else None
        value = Seq(tuple(self.element(part) for part in parts), "tuple") if parts else self.binding(node.value)
        if value is None:
            raise self.error(node, "a generator must yield a value")
        saved = (self.env, self.module, self.consumer, self.types, self.frames, self.maybe_unbound, self.sequences)
        self.env, self.module, self.consumer, self.types = (
            consumer.env,
            consumer.module,
            consumer.outer,
            consumer.types,
        )
        self.frames, self.sequences = list(consumer.frames), consumer.sequences
        self.maybe_unbound = dict(consumer.unbound)
        try:
            self.unpack(consumer.target, value, consumer.target)
            for statement in consumer.body:
                self.stmt(statement)
        finally:
            self.env, self.module, self.consumer, self.types, self.frames, self.maybe_unbound, self.sequences = saved

    def items_over_tensor(self, call: ast.Call, names: int) -> ast.Call:
        """`items(x)` over a parameter or field as `items` over its first axes, one for each of the `names`.

        So `for i in items(x)` goes over the rows of a matrix, and `for i, j in items(x)` over its elements."""
        if len(call.args) != 1 or call.keywords or not isinstance(whole := call.args[0], ast.Name | ast.Attribute):
            return call
        match self.binding(whole):
            case StructVal(definition=definition) if axes := storage_axes(definition.name):
                rank = len(axes)
            case TensorVal(ref=ref):
                rank = ref.type.rank
            case _:
                return call
        if rank < 1:
            raise self.error(call, f"items(x) takes a tensor of rank 1 or more, and `{ast.unparse(whole)}` has rank 0")
        counts: list[ast.expr] = [shape_of(whole, axis) for axis in range(min(rank, names))]
        return located(ast.Call(call.func, counts, []), call)

    def items(self, node: ast.For, call: ast.Call) -> None:
        """`for i in items(n)`: the passes of this thread, or those of a `range` inside another such loop."""
        targets = node.target.elts if isinstance(node.target, ast.Tuple) else [node.target]
        call = self.items_over_tensor(call, len(targets))
        names = [target.id for target in targets if isinstance(target, ast.Name)]
        if not call.args or call.keywords or len(names) != len(targets) or len(names) != len(call.args):
            raise self.error(
                node,
                "a loop over the items of a thread is `for i in items(n):`, or `for i, j in items(n, m):` with one "
                "name for each count",
            )
        if not self.owned:
            ItemsLoop(self, node, call, names).emit()
            self.maybe_unbound |= dict.fromkeys(names, "target")
            return
        inner: list[ast.stmt] = node.body
        for target, count in reversed([*zip(targets, call.args, strict=True)]):
            inner = [ast.For(target, call_to("range", count), inner, [])]
        self.synthetic(inner, node)

    def whole_rows(self, body: tuple[Stmt, ...], outside: Collection[str]) -> tuple[Stmt, ...]:
        """`body`, which one thread or one block runs, with its loops over rows as whole-row operations."""
        if AS_WRITTEN in self.values:
            return body
        known, loops = {*self.locals, *self.tiles}, RowLoops(self, body, outside)
        whole = loops.taken(body)
        if not loops.shared and loops.has_rows(whole):
            loops = RowLoops(self, whole, outside)
            whole = loops.taken(whole)
        whole = loops.forwarded(whole)
        used = known | {each.var.name for each in walk(whole) if isinstance(each, Assign | TileAssign)}
        self.locals = {name: var for name, var in self.locals.items() if name in used}
        self.tiles = {name: var for name, var in self.tiles.items() if name in used}
        return whole

    @staticmethod
    def is_placed(body: tuple[Stmt, ...]) -> bool:
        """Whether `body` reads which thread runs it, or meets the others."""
        found = (each for statement in walk(body) for root in children(statement) for each in nested(root))
        return any(isinstance(each, Intrinsic | Atomic) and not is_elementwise(each) for each in found)

    def shared_loops(self) -> dict[Expr, ItemLoop]:
        """The loops over items by the index of their passes, and how the threads share out each."""
        return {
            index: ItemLoop(
                counts=tuple(count for _, count in axes),
                indexes=tuple(var for var, _ in axes),
                shares=(*(self.meant(count) for _, count in axes), run, apart),
            )
            for (total, index, components), (_, run, apart) in zip(self.item_loops, self.item_grids, strict=True)
            for axes in (components or ((index, total),),)
        }

    @staticmethod
    def repeats_items(statement: Stmt) -> bool:
        """Whether a statement is a loop that runs loops over items inside it."""
        inside = isinstance(statement, For | While) and walk(statement.body)
        plain = isinstance(statement, For) or (isinstance(statement, While) and statement.items is None)
        return plain and any(isinstance(each, While) and each.items is not None for each in inside or ())

    def loop_else(self, node: ast.For | ast.While) -> None:
        """The `else` clause of a loop, which runs after it unless the `stop` flag of a `break` is set."""
        if isinstance(node, ast.For) and isinstance(node.iter, ast.Call):
            name = getattr(self.module.sketch(node.iter.func), "__name__", None)
            if name in ("items", "pipelined"):
                raise self.error(node, f"`else` on `{name}(...)` is not supported; put the code after the loop")
        leaving = self.leaving(node, None)
        breaks = leaving is not None and leaving.breaks
        leave = leaving.stop if leaving is not None and breaks else None
        if isinstance(node, ast.For):
            self.for_loop(located(ast.For(node.target, node.iter, node.body, []), node), leave)
        else:
            self.while_loop(located(ast.While(node.test, node.body, []), node), leave)
        if leaving is not None and breaks:
            self.synthetic(leaving.unless_stopped(node.orelse, node), node)
        else:
            for statement in node.orelse:
                self.stmt(statement)

    def indexes_by_target(self, node: ast.For) -> bool:
        """Whether a `for` over a constant `range` indexes a register sequence, and so is unrolled."""
        if not (isinstance(node.target, ast.Name) and self.sequence_candidate(node.iter, ranges=True)):
            return False
        target = node.target.id
        return any(
            isinstance(found, ast.Subscript)
            and self.sequence_candidate(found.value)
            and any(isinstance(name, ast.Name) and name.id == target for name in ast.walk(found.slice))
            for statement in node.body
            for found in ast.walk(statement)
        )

    def hoisted_calls(self, node: ast.For) -> bool:
        """Loop over what a device function returns by binding each such call to a fresh name first.

        Its result is known to be a register sequence only once it is compiled."""
        loop = node.iter
        wrapped = isinstance(loop, ast.Call) and dotted(loop.func) in ("enumerate", "zip")
        iterables = loop.args if wrapped and isinstance(loop, ast.Call) else [loop]
        names = {
            index: self.fresh("_returned")
            for index, iterable in enumerate(iterables)
            if isinstance(iterable, ast.Call)
            and isinstance(iterable.func, ast.Name)
            and iterable.func.id not in self.env
            and (found := self.module.lookup(iterable.func.id)) is not None
            and isinstance(found[1], ast.FunctionDef)
            and self.generator_of(iterable) is None
        }
        if not names:
            return False
        bound = [assign_to(name, iterables[index]) for index, name in names.items()]
        loads = [name_read(names[k]) if k in names else it for k, it in enumerate(iterables)]
        source = ast.Call(loop.func, loads, loop.keywords) if wrapped and isinstance(loop, ast.Call) else loads[0]
        self.synthetic([*bound, ast.For(node.target, source, node.body, [])], node)
        return True

    def stmt_For(self, node: ast.For) -> None:
        if node.orelse:
            self.loop_else(node)
        else:
            self.for_loop(node, None)

    def row_loop(self, node: ast.For) -> ast.For | None:
        """`for value in x[i]` as the `range` loop over the axis the subscript leaves whole, else None.

        `enumerate(x[i])` counts that loop, and `zip(x[i], y[i])` ends it with the shorter row."""
        counter: ast.expr = name_set(self.fresh("_element"))
        targets, rows = [node.target], [node.iter]
        match node.iter, node.target:
            case ast.Call(func=ast.Name(id="enumerate"), args=[row]), ast.Tuple(elts=[ast.Name() as counted, value]):
                counter, targets, rows = counted, [value], [row]
            case ast.Call(func=ast.Name(id="zip"), args=given, keywords=[]), ast.Tuple(elts=elements):
                targets, rows = elements, given
        index = name_read(ast.unparse(counter))
        found = [each for row in rows if (each := self.row_element(row, index)) is not None]
        if not rows or not len(targets) == len(rows) == len(found):
            return None
        firsts = [ast.Assign([target], element) for target, (element, _) in zip(targets, found, strict=True)]
        counts = list({ast.unparse(extent): extent for _, extent in found}.values())
        count = counts[0] if len(counts) == 1 else call_to("min", *counts)
        return located(ast.For(counter, call_to("range", count), [*firsts, *node.body], []), node)

    def row_element(self, row: ast.expr, index: ast.Name) -> tuple[ast.expr, ast.expr] | None:
        """The element of a row `x[i]` or a vector `x` at `index`, and how many it has; None for others."""
        tensor, taken = (row.value, row.slice) if isinstance(row, ast.Subscript) else (row, ast.Slice())
        if not isinstance(tensor, ast.Name | ast.Subscript) or (tensor is row and not self.owned):
            return None
        if self.sequence_candidate(tensor) or root(tensor) not in self.env:
            return None
        if not isinstance(held := self.based(tensor), TensorVal):
            return None
        places = whole_axes(taken, len(held.free))
        whole = [axis for axis, each in enumerate(places) if isinstance(each, ast.Slice)]
        if len(whole) != 1 or ast.unparse(places[whole[0]]) != ":":
            return None
        places[whole[0]] = index
        return ast.Subscript(tensor, ast.Tuple(places, ast.Load()), ast.Load()), shape_of(tensor, whole[0])

    def for_loop(self, node: ast.For, leave: str | None) -> None:
        """Capture a `for` loop of a form a kernel admits.

        leave: the `stop` flag of a `for ... else` whose `break` ends the loop. Each form that cannot end early
        refuses its `break` at the statement."""
        loop = node.iter
        if isinstance(loop, ast.Call) and self.own_loop(node, loop):
            return
        if not self.sequence_candidate(loop) and self.hoisted_calls(node):
            return
        if self.sequence_candidate(loop) or self.indexes_by_target(node):
            self.unrolled_loop(node, leave)
        elif (row := self.row_loop(node)) is not None:
            self.for_loop(row, leave)
        elif isinstance(loop, ast.Call) and (generator := self.generator_of(loop)) is not None:
            self.generator_loop(node, loop, generator, leave)
        elif not (isinstance(loop, ast.Call) and self.python_loop(node, loop, leave)):
            raise self.error(
                node,
                "a `for` loop in a kernel iterates `range`, `reversed`, `zip`, `enumerate`, `items`, `pipelined`, "
                f"a register sequence or a generator of a kernel, not `{ast.unparse(loop)}`",
            )

    def own_loop(self, node: ast.For, loop: ast.Call) -> bool:
        """Capture a loop over `items` or `pipelined`, and say whether it was one."""
        match getattr(self.module.sketch(loop.func), "__name__", None):
            case "items":
                self.items(node, loop)
            case "pipelined":
                self.pipelined(node, loop)
            case _:
                return False
        return True

    def unrolled_loop(self, node: ast.For, leave: str | None) -> None:
        """A loop over the items of a register sequence, whose body is captured once for each."""
        source = self.pass_source(node, leave)
        stored = [each for part in source for each in ast.walk(part) if isinstance(each, ast.Name)]
        rebound = {each.id for each in stored if isinstance(each.ctx, ast.Store)}
        names = [each.id for each in ast.walk(node.target) if isinstance(each, ast.Name)]
        found = {name: self.env.get(name) for name in names}
        held = {name: var for name, var in found.items() if isinstance(var, Var) and var.name in self.locals}
        for item in self.settled_sequence(self.compile_sequence(node.iter), self.module.span(node), rebound).items:
            self.unpack(node.target, item, node.target, unrolled=True)
            for statement in source:
                self.stmt(statement)
        for name, var in held.items():
            last = self.env[name]
            self.env[name] = var
            if self.is_rebound(node.target):
                self.assign_name(name, last, node, self.module.span(node))

    def pass_source(self, node: ast.For, leave: str | None) -> Sequence[ast.stmt]:
        """The statements of a pass whose loop is written out, and whose `continue` sets a flag."""
        if left := next((each for each in loop_exits.exits(node.body) if isinstance(each, ast.Break)), None):
            raise self.error(
                left, "`break` cannot leave a loop whose body is copied for each item: loop over a `range`"
            )
        leaving = self.leaving(node, leave)
        return node.body if leaving is None else leaving.body(node.body, node)

    def generator_loop(
        self,
        node: ast.For,
        loop: ast.Call,
        generator: tuple[Module, ast.FunctionDef, StructVal | None],
        leave: str | None,
    ) -> None:
        """A loop over what a generator yields, whose body is captured at each `yield`."""
        source, (module, fn, owner) = list(self.pass_source(node, leave)), generator
        known, entry = set(self.env), dict(self.maybe_unbound)
        frames, unbound = tuple(self.frames), dict(self.maybe_unbound)
        scope = self.env, self.module, self.types
        consumer = Consumer(*scope, node.target, source, self.consumer, frames, unbound, self.sequences)
        self.inline(module, fn, loop, owner, consumer)
        self.join_arms(known, [(entry, known)], "loop")

    def python_loop(self, node: ast.For, loop: ast.Call, leave: str | None) -> bool:
        """Capture a loop over `enumerate`, `reversed`, `zip` or `range`, and say whether it was one."""
        match loop, node.target:
            case ast.Call(func=ast.Name(id="enumerate")), _:
                self.enumerate_loop(node, loop, leave)
            case ast.Call(func=ast.Name(id="reversed"), args=[ast.Call(func=ast.Name(id="range"), args=bounds)]), _ if (
                len(bounds) in (1, 2)
            ):
                first, stop = bounds if len(bounds) == 2 else (ast.Constant(0), *bounds)
                last, before = (ast.BinOp(each, ast.Sub(), ast.Constant(1)) for each in (stop, first))
                source = call_to("range", last, before, ast.UnaryOp(ast.USub(), ast.Constant(1)))
                self.for_loop(located(ast.For(node.target, source, node.body, []), node), leave)
            case ast.Call(func=ast.Name(id="zip" | "reversed")), _:
                raise self.error(
                    loop,
                    f"`{ast.unparse(loop)}` steps through values of a length known only at launch: loop over one "
                    "`range` and index each of them",
                )
            case ast.Call(func=ast.Name(id="range")), ast.Name(id=name):
                self.range_loop(node, loop, name, leave)
            case _:
                return False
        return True

    def enumerate_loop(self, node: ast.For, loop: ast.Call, leave: str | None) -> None:
        """`for i, x in enumerate(iterable, start)` as the loop over the iterable, with a counter beside it."""
        args = self.arguments(loop, ("iterable",), ("start",))
        if not isinstance(node.target, ast.Tuple) or len(node.target.elts) != 2:
            raise self.error(node.target, "a runtime enumerate loop needs a two-tuple target `(index, value)`")
        index, inner = node.target.elts
        counter = self.fresh("_enumerate")
        self.assigned[counter] = 2
        start = self.expr(args["start"]) if "start" in args else Const(PY_INT, 0, span=self.module.span(node))
        self.assign_name(counter, self.coerce(start, I64, node), node, self.module.span(node))
        body = [
            ast.Assign([index], name_read(counter)),
            ast.AugAssign(name_set(counter), ast.Add(), ast.Constant(1)),
            *node.body,
        ]
        self.for_loop(located(ast.For(inner, args["iterable"], body, []), node), leave)

    def range_loop(self, node: ast.For, loop: ast.Call, target: str, leave: str | None) -> None:
        """A loop over a `range` of runtime numbers, one loop of the device."""
        if self.is_kept(target, node):
            first, target = ast.Assign([node.target], name_read(counter := self.fresh("_count"))), counter
            node = located(ast.For(name_set(counter), loop, [first, *node.body], []), node)
        start, stop, step = self.range_bounds(loop)
        if step < 0:
            self.descending_loop(node, target, start, stop, step, leave)
            return
        span, dtype = self.module.span(node), start.dtype
        stop = self.supplied(stop, span)
        counts = self.is_count(start) and self.is_count(stop)
        if not isinstance(stop, Const):
            stop = self.expr(self.hold(stop, node, "_stop"))
        leaving = self.leaving(node, leave)
        if leaving is not None and leaving.breaks:
            self.leaving_range(node, target, start, stop, step, leaving)
            return
        var = self.declare(target, dtype, node, hoist=False)
        (self.launch_counts.add if counts else self.launch_counts.discard)(var.name)
        self.passing[var.name] = start, stop, step
        source = node.body if leaving is None else leaving.body(node.body, node)
        with self.under(start, stop), self.loop_body(target=target, runs=runs_a_pass(start, stop, step)):
            body = self.block(source)
        self.out.append(
            For(var, self.coerce(start, dtype, node), self.coerce(stop, dtype, node), step, body, span=span)
        )

    def descending_loop(self, node: ast.For, target: str, lo: Expr, hi: Expr, step: int, leave: str | None) -> None:
        """A `range` loop with a step below 0, as a loop over a count that its variable is worked out from."""
        span, dtype = self.module.span(node), lo.dtype
        first, last = self.hold(lo, node, "_first"), self.hold(hi, node, "_last")
        count = self.binary(Op.SUB, self.expr(first), self.expr(last), node)
        if step != -1:
            count = self.binary(Op.ADD, count, Const(PY_INT, -step - 1, span=span), node)
            count = self.binary(Op.DIV, count, Const(PY_INT, -step, span=span), node)
        runs = self.binary(Op.LT, self.expr(last), self.expr(first), node)
        stop = self.hold(Select(dtype, runs, count, Const(dtype, 0, span=span), span=span), node, "_count")
        if isinstance(existing := self.env.get(target), Var) and existing.name not in self.locals:
            del self.env[target]
        counter = self.fresh("_iteration")
        away = ast.BinOp(name_read(counter), ast.Mult(), ast.Constant(-step)) if step != -1 else name_read(counter)
        body = [assign_to(target, ast.BinOp(first, ast.Sub(), away)), *node.body]
        self.for_loop(located(ast.For(name_set(counter), call_to("range", stop), body, []), node), leave)

    def is_kept(self, name: str, loop: ast.For) -> bool:
        """Whether a name that `loop` counts with is changed there, or held a number and is read from then on."""
        if self.function is None or not self.is_rebound(loop.target):
            return False
        inside = [
            each for part in loop.body for each in ast.walk(part) if isinstance(each, ast.Name) and each.id == name
        ]
        if any(isinstance(each.ctx, ast.Store) for each in inside):
            return True
        if name in self.maybe_unbound or self.env.get(name) not in self.locals.values():
            return False
        nodes = walked(self.function)
        ends = loop.end_lineno or 0
        around = [each for each in nodes if isinstance(each, ast.For | ast.While) and (each.end_lineno or 0) >= ends]
        first = min(each.lineno for each in (loop, *around))
        reads = [each for each in nodes if isinstance(each, ast.Name) and each.id == name and each.lineno >= first]
        return any(isinstance(each.ctx, ast.Load) and each not in inside for each in reads)

    def is_rebound(self, target: ast.expr) -> bool:
        """Whether a loop statement binds `target`, not a generator, whose names are its own."""
        nodes = walked(self.function) if self.function else ()
        return any(isinstance(each, ast.For) and target in ast.walk(each.target) for each in nodes)

    def supplied(self, stop: Expr, span: Span) -> Expr:
        """The end of a loop in a row of an `items` loop, by value where the launch has supplied that length.

        A length it has not is noted, for a row of tiles asks the launch for it."""
        extent = self.meant(stop)
        if (
            not self.item_loops
            or self.item_loops[-1][2]
            or not isinstance(extent, Dim)
            or extent.tensor.space is not Space.GLOBAL
        ):
            return stop
        key = f"{'.'.join(extent.tensor.path)}.shape.{extent.axis}"
        if type(found := self.values.get(key)) is int:
            return Const(PY_INT, found, span=span, argument=key)
        self.row_lengths.append(key)
        return stop

    def leaving_range(
        self, node: ast.For, target: str, lo: Expr, hi: Expr, step: int, leaving: loop_exits.Leaving
    ) -> None:
        """A `range` loop that a `break` can end: a `while` over a counter, kept as the `break` left it."""
        span, dtype = self.module.span(node), lo.dtype
        counter, end = self.fresh("_index"), self.fresh("_end")
        if not (isinstance(bound := self.env.get(target), Var) and bound.name in self.locals):
            self.declare(target, dtype, node)
        index = self.declare(counter, dtype, node)
        self.out.append(Assign(index, self.coerce(lo, dtype, node), span=span))
        self.env[end], self.passing[index.name] = hi, (lo, hi, step)
        test = ast.Compare(name_read(counter), [ast.Lt()], [name_read(end)])
        step_counter = ast.AugAssign(name_set(counter), ast.Add(), ast.Constant(step))
        body = [
            assign_to(target, name_read(counter)),
            *leaving.body(node.body, node),
            *leaving.unless_stopped([step_counter], node),
        ]
        self.pass_loop(leaving.test(test), body, node)

    def pipelined(self, node: ast.For, call: ast.Call) -> None:
        """`for ks in pipelined(extent, tile)`: a loop over the tiles of an axis, `ks` the slice of each."""
        args = self.arguments(call, ("extent", "tile"), ("stages",))
        if not isinstance(node.target, ast.Name) or next(loop_exits.exits(node.body), None) is not None:
            raise self.error(node, "a `pipelined` loop binds one name and runs every tile, with no break or continue")
        extent, span = self.expr(args["extent"]), self.module.span(node)
        size = int(self.const_value(args["tile"], "a tile size"))
        dtype = self.arith.common(PY_INT, extent.dtype)
        if dtype is None or not (dtype.is_int or dtype == PY_INT) or size <= 0:
            raise self.error(
                call, f"`pipelined` needs an integer extent and a positive tile, got {extent.type} and {size}"
            )
        depth = self.check_pipeline(args.get("stages"))
        start = Var(dtype, self.fresh(f"{node.target.id}_start"), span=span)
        self.env[node.target.id] = SliceExpr(SliceType(size), start, span=span)
        self.maybe_unbound.pop(node.target.id, None)
        with self.under(extent), self.loop_body():
            body = self.block(node.body)
        del self.env[node.target.id]
        low, high = self.coerce(Const(PY_INT, 0, span=span), dtype, node), self.coerce(extent, dtype, node)
        loop = For(start, low, high, size, body, pipelined=True, span=span)
        self.out.extend(ReadAhead(self, loop, depth).loops())

    def check_pipeline(self, stages: ast.expr | None) -> int | None:
        """The checked stage count of a loop, None where it is left out, None or a config field of None."""
        if stages is None or names_none(stages):
            return None
        match depth := self.binding(stages):
            case Auto():
                return None
            case Const(value=int() as count) if not isinstance(count, bool) and count > 0:
                return count
        refusal = self.error(
            stages, f"stages is a positive count, or left out for the compiler to pick, got `{ast.unparse(stages)}`"
        )
        entries = self.entry_params(depth) if isinstance(depth, Expr) else ()
        raise NeedsConstant(refusal, entries) if entries else refusal
