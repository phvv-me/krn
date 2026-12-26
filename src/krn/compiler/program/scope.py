import ast
import copy
from collections.abc import Collection, Iterable, Mapping, Sequence
from typing import Self

from ...facts.targets import Target
from ...frontend.iteration import items
from ..binding import parameters
from ..comprehension import substituted
from ..constants import SHORT
from ..ir import TensorType
from ..source import Module
from ..views import root
from ..whole.elements import Elements
from ..whole.flow import bound_by, exposed, names, nodes_of, reads_of
from ..whole.loops import filled
from ..whole.shapes import Shapes
from .syntax import assigned, leaving, needs, pairs_of, parsed

HOSTED = frozenset({"abs", "bool", "float", "int", "len", "max", "min", "pow", "range", "round", "sum"})


class Scope:
    """What the names of a kernel stand for between two of its steps.

    arrays: the type of each array.
    bound: every name that the program holds, in the order in which it got them.
    device: the numbers that the device alone holds.
    light: the definitions of numbers that cost a few operations, which each step that needs one computes again.
    same: every name that may stand for the array that a name stands for, by that name.
    views: what stands for each name of a view, None where the statements before went more than one way."""

    def __init__(self, fn: ast.FunctionDef, module: Module, arrays: Mapping[str, TensorType], target: Target) -> None:
        self.arrays, self.module, self.target = dict(arrays), module, target
        self.bound = dict.fromkeys(each.arg for each in parameters(fn))
        self.device, self.same = set[str](), dict[str, set[str]]()
        self.light: Sequence[ast.stmt] = ()
        self.shapes = Shapes(self.arrays)
        self.views: Mapping[str, ast.expr | None] = {}

    def _is_apart(self, node: ast.AST, own: set[str]) -> bool:
        """Whether a node makes an array or a fold without the names `own`, or swaps arrays."""
        match node:
            case ast.Assign(targets=[ast.Name()], value=made):
                whole = self.reads_device(made) and self.goes_over(made) and names(made).isdisjoint(own)
                return whole and not any(isinstance(each, ast.GeneratorExp) for each in ast.walk(made))
            case ast.Assign(targets=[ast.Tuple(elts=targets)], value=ast.Tuple(elts=swapped) as made):
                return len(targets) == len(swapped) and not names(made).isdisjoint(self.arrays)
        return False

    def _parts(self, statements: Iterable[ast.stmt]) -> dict[str, ast.expr]:
        """The view of an array that each name for one stands for, of those that `statements` give."""
        parts: dict[str, ast.expr] = {}
        for name, made in pairs_of(statements):
            part = substituted(made, parts)
            if self.shapes.extents(part) and self.shapes.views(part):
                parts[name] = part
        return parts

    def _stores(self, call: ast.Call) -> bool:
        """Whether a call may store into the arrays it takes, as an atomic or a function of the program does."""
        called = ast.unparse(call.func)
        own = [each for each in self.light if isinstance(each, ast.FunctionDef) and each.name == called]
        written = own or [found[1] for found in [self.module.lookup(called)] if found is not None]
        kinds = (ast.AugAssign, ast.Expr)
        return "atomic." in called or any(
            isinstance(each, kinds) or (isinstance(each, ast.Subscript) and isinstance(each.ctx, ast.Store))
            for each in nodes_of(written)
        )

    def closure(self, *read: ast.expr, body: Iterable[ast.stmt] = ()) -> tuple[list[ast.stmt], set[str]]:
        """The definitions that `read` and `body` need, in their order, and every name that all of these read."""
        wanted = exposed(body, set()).union(*map(reads_of, read))
        before: list[ast.stmt] = []
        for each in reversed(self.light):
            if assigned(each) & wanted:
                before.insert(0, each)
                wanted |= needs(each)
        return before, wanted

    def copied(self) -> Self:
        """The same scope for steps that may be given up. What may be one array there may be one here too."""
        other = copy.copy(self)
        other.arrays, other.bound, other.device = {**self.arrays}, {**self.bound}, {*self.device}
        other.shapes = Shapes(other.arrays)
        return other

    def counted(self, over: ast.expr) -> tuple[ast.expr, str] | None:
        """Where a `range` starts and how many numbers it gives, None where only the launch tells the count."""
        start: ast.expr = ast.Constant(0)
        match over:
            case ast.Call(func=ast.Name(id="range"), args=[count], keywords=[]):
                pass
            case ast.Call(func=ast.Name(id="range"), args=[start, stop], keywords=[]):
                count = ast.BinOp(stop, ast.Sub(), start)
            case ast.Call(args=[count], keywords=[]) if self.is_parallel(over):
                text = ast.unparse(count)
                count = ast.parse(f"{text}.shape[0]" if text in self.arrays else text, mode="eval").body
            case _:
                return None
        numbers = self.closure(count)[1] & self.bound.keys() - self.arrays.keys()
        return None if numbers or self.reads_device(count) else (start, ast.unparse(count))

    def define(self, name: str, kind: TensorType | None = None, *, on_device: bool = False) -> None:
        """Have the program hold `name`, an array of `kind` or a number."""
        self.forget(name)
        self.bound[name] = None
        if kind is not None:
            self.arrays[name] = kind
        if on_device:
            self.device.add(name)

    def enter(self, loop: ast.For | ast.While) -> None:
        """Know before the first pass of a loop what an earlier pass may have done."""
        given = self.given(loop)
        for name in names(loop.target) if isinstance(loop, ast.For) else ():
            self.define(name)
        for each in nodes_of(loop.body):
            if isinstance(each, ast.Assign | ast.AugAssign) and self.reads_device(each.value):
                self.device |= bound_by(each) - self.arrays.keys()
        for name, made in pairs_of(loop.body):
            if isinstance(made, ast.Name):
                self.join(name, made.id)
        self.views = {name: None if name in given else view for name, view in self.views.items()}

    def forget(self, name: str) -> None:
        """Drop what `name` stood for, and the views of it, since a statement gives it another value."""
        self.light = [each for each in self.light if name not in assigned(each)]
        self.device.discard(name)
        self.arrays.pop(name, None)
        self.views = {
            own: None if view is None or name in names(view) else view
            for own, view in self.views.items()
            if name != own
        }

    def given(self, statement: ast.stmt) -> set[str]:
        """The names that a statement gives another value, and not only another element."""
        parts = self.arrays.keys() | self.views.keys()
        bound = (bound_by(each) - (parts if isinstance(each, ast.AugAssign) else set()) for each in ast.walk(statement))
        return set().union(*bound)

    def gives_parts(self, statement: ast.For, kept: Collection[str]) -> bool:
        """Whether a loop gives what one launch does not: arrays, its last index, or the end of the kernel."""
        made = (each for each in nodes_of(statement.body) if isinstance(each, ast.Assign) and bound_by(each) & {*kept})
        last = not names(statement.target).isdisjoint(kept)
        return last or any(leaving(statement)) or any(self.shapes.extents(each.value) for each in made)

    def goes_over(self, node: ast.AST) -> bool:
        """Whether a node goes over an array or a range, and does not only read some elements."""
        match node:
            case ast.Attribute(attr="shape" | "dtype") | ast.Call(func=ast.Name(id="len")):
                return False
            case ast.Subscript(value=ast.Name(id=name), slice=index) if name in self.arrays:
                places = index.elts if isinstance(index, ast.Tuple) else [index]
                whole = len(places) < self.arrays[name].rank or any(isinstance(each, ast.Slice) for each in places)
                return whole or any(map(self.goes_over, places))
            case ast.Name(id=name):
                return name in self.arrays or name in self.views
            case ast.For(iter=ast.Call(func=ast.Name(id="range"), args=[ast.Constant(value=int(count))]), body=body):
                return count > SHORT or any(map(self.goes_over, body))
        loops = isinstance(node, ast.GeneratorExp | ast.ListComp | ast.For | ast.While)
        return loops or any(map(self.goes_over, ast.iter_child_nodes(node)))

    def holds_loops(self, statement: ast.stmt) -> bool:
        """Whether a plain loop holds loops over `items` or stores into whole arrays."""
        for each in ast.walk(statement):
            match each:
                case ast.For(iter=over) if self.is_parallel(over):
                    return True
                case ast.AugAssign(target=target) | ast.Assign(targets=[target]) if self.shapes.extents(target):
                    return True
        return False

    def holds_steps(self, statement: ast.For | ast.While) -> bool:
        """Whether a plain loop makes arrays or folds that are no part of one row of its pass."""
        own = names(statement.target) if isinstance(statement, ast.For) else set()
        return any(self._is_apart(each, own) for each in nodes_of(statement.body))

    def is_parallel(self, over: ast.expr) -> bool:
        """Whether a loop goes over `items`, whose passes run at the same time."""
        return isinstance(over, ast.Call) and self.module.sketch(over.func) is items

    def join(self, *given: str) -> None:
        """Have the names `given`, and those that stood for the array of one of them, stand for one array."""
        joined = set().union(*(self.same.get(each, {each}) for each in given))
        self.same |= dict.fromkeys(joined, joined)

    def makes(self, statement: ast.stmt) -> bool:
        """Whether a statement gives a name an array or a fold, so that a step of its own computes it."""
        found = [each for each in ast.walk(statement) if isinstance(each, ast.Assign | ast.AugAssign)]
        return any(bound_by(each) - self.arrays.keys() and self.goes_over(each.value) for each in found)

    def meet(self, views: Mapping[str, ast.expr | None]) -> None:
        """Keep the views that are the same in `views`, which another way through the program leaves."""
        kept = {name for name, view in self.views.items() if views.get(name) is view}
        self.views = {name: self.views[name] if name in kept else None for name in self.views.keys() | views.keys()}

    def needed(self, later: Iterable[ast.stmt]) -> set[str]:
        """The names that the statements `later` need, through the views that they read too."""
        found = exposed(later, set())
        return found.union(*(names(view) for name, view in self.views.items() if view is not None and name in found))

    def reads_device(self, node: ast.AST) -> bool:
        """Whether a node reads what only the device holds: elements of an array or a number made from them."""
        return self.shapes.reads(node) or not reads_of(node).isdisjoint(self.device)

    def runs_on_device(self, node: ast.AST) -> bool:
        """Whether a node reads the device or calls krn, so that Python cannot run it between launches."""
        calls = [each.func for each in ast.walk(node) if isinstance(each, ast.Call)]
        return self.reads_device(node) or not all(isinstance(each, ast.Name) and each.id in HOSTED for each in calls)

    def spread(self, statement: ast.stmt) -> list[ast.stmt]:
        """A statement with each store of one number into a whole array written as the loop over its elements."""
        match statement:
            case ast.If(test=test, body=body, orelse=orelse):
                inner = ([own for each in part for own in self.spread(each)] for part in (body, orelse))
                return [ast.copy_location(ast.If(test, *inner), statement)]
            case (
                ast.Assign(targets=[ast.Subscript() as target], value=number)
                | ast.AugAssign(target=target, value=number)
            ) if self.shapes.extents(target) and not self.shapes.extents(number):
                update = statement.op if isinstance(statement, ast.AugAssign) else None
                return parsed("\n".join(filled(target, number, Elements(self.arrays), update)), statement)
        return [statement]

    def stored(self, *statements: ast.stmt) -> set[str]:
        """The arrays that `statements` store into, or that they pass on whole, by each name that they have."""
        stored, parts = set[str](), self._parts(statements)
        for each in nodes_of(statements):
            match each:
                case ast.Subscript(ctx=ast.Store()):
                    stored.add(root(each))
                case ast.AugAssign(target=ast.Name(id=name)):
                    stored.add(name)
                case ast.Call() | ast.Expr() if isinstance(each, ast.Expr) or self._stores(each):
                    stored |= names(each)
        stored |= {root(parts[name]) for name in stored & parts.keys()}
        return stored.union(*(self.same.get(each, ()) for each in stored)) & self.arrays.keys()
