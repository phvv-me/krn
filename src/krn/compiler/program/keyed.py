import ast
import copy
from collections.abc import Callable, Iterator, Mapping, Sequence

from ...runtime.settings import current_settings
from ..bounds import conjuncts
from ..comprehension import substituted
from ..constants import LOAD
from ..contract import Reproducibility
from ..whole.elements import Elements
from ..whole.flow import exposed, names, nodes_of
from .folds import Replaced, extreme, unskipped, way_of
from .syntax import assigned, assignment, looped, placed, spelled
from .writer import Writer

SAFE = frozenset({"abs", "float", "max", "min"})
WORK = 64
YES = ast.Constant(True)


class Unkeyed(Exception):
    """A loop over keys that has to read every item for each of them."""


class Keyed:
    """A loop over keys whose folds take the items of one key each: `if key[i] == g: total += x[i]`.

    It reads every item once for each key. One pass over the items instead adds each to the total of its own key: of
    300,000 items and 4,096 keys, the folds took an M4 Pro 10,984 us and the pass 30 (2026-12-26).

    body: what the loop does, with a loop of its own for each fold.
    count: how many keys there are.
    key: the name that the loop counts them with.
    moving: the names that a pass of it gives, and the arrays that it stores into.
    scatters: the pass over the items for each of the folds."""

    def __init__(self, writer: Writer, loop: ast.For) -> None:
        self.scope, self.writer, self.loop = writer.scope, writer, loop
        self.key, self.count = self.counted(loop)
        self.body = [line for own in loop.body for line in self._apart(own)]
        given = set[str]().union(*map(assigned, self.body))
        self.moving = given | {self.key} | self.scope.stored(loop)
        folds = [each for each in self.body if isinstance(each, ast.For) and self._asks(each)]
        self.scatters = {each: Scatter(self, each) for each in folds}
        rest = [each for each in self.body if each not in folds]
        self.totals = [name for each in self.scatters.values() for name in each.ways]
        self.starts = [each for each in rest if assigned(each) & {*self.totals}]
        values = [each.value for each in self.starts if isinstance(each, ast.Assign)]
        free = len(values) == len(self.totals) and all(names(each) & self.moving <= {self.key} for each in values)
        exact = current_settings().numerics.reproducibility is not Reproducibility.NATIVE
        matched = any(isinstance(each, ast.Compare) and _matches(each) for each in nodes_of(rest))
        if not (folds and free) or exact or matched or exposed(self.body, {self.key}) & given:
            raise Unkeyed

    def _apart(self, own: ast.stmt) -> list[ast.stmt]:
        """A statement after a loop for each sum in it, of a generator or a mask, that asks for the key."""
        lines, found = list[ast.stmt](), dict[str, ast.expr]()
        for node in ast.walk(own) if isinstance(own, ast.Assign | ast.AugAssign) else ():
            for index, items, test, term in self._summed(node):
                name = self.writer.name("total")
                found[ast.unparse(node)] = ast.Name(name, LOAD)
                change = ast.AugAssign(ast.Name(name, ast.Store()), ast.Add(), term)
                loop = ast.For(index, items, [ast.If(test, [change], [])], [])
                lines += [assignment(name, ast.Constant(0), own), placed(loop, own)]
        return [*lines, Replaced(found).visit(copy.deepcopy(own))] if found else [own]

    def _asks(self, node: ast.AST) -> bool:
        """Whether a test in `node` compares the key with another number."""
        tests = (each for each in ast.walk(node) if isinstance(each, ast.Compare))
        return any(self.key in map(ast.unparse, (each.left, *each.comparators)) for each in tests)

    def _summed(self, node: ast.AST) -> Iterator[tuple[ast.expr, ast.expr, ast.expr, ast.expr]]:
        """What the sum `node` counts its items with, what it goes over, what it asks for and what it adds."""
        shapes = Elements(self.scope.arrays)
        match node:
            case ast.Call(func=ast.Name(id="sum"), args=[ast.GeneratorExp(elt=term, generators=[over])]) if over.ifs:
                yield over.target, over.iter, ast.BoolOp(ast.And(), [YES, *over.ifs]), term
            case ast.Call(func=ast.Attribute(value=mask, attr="sum"), args=[], keywords=[]) if (
                self._asks(mask) and shapes.is_test(mask) and len(shapes.extents(mask)) == 1
            ):
                item = ast.Name(self.writer.name("item"))
                items = ast.Call(ast.Name("range"), [*shapes.extents(mask)], [])
                yield item, items, shapes.at(mask, [item]), ast.Constant(1)

    def add(self, block: Callable[[Sequence[ast.stmt], Sequence[ast.stmt]], None], rest: Sequence[ast.stmt]) -> None:
        """Add the step that starts the totals, those that go over the items, and by `block` the rest of the loop."""
        typed = [looped(each.item, "range(0)", fold.body, fold) for fold, each in self.scatters.items()]
        starts = [*self.starts, *typed]
        rows = self.writer.rows(self.key, (ast.Constant(0), self.count), starts, self.totals, self.loop)
        arrays, last = dict(zip(self.totals, rows, strict=True)), copy.copy(self.loop)
        last.body = []
        for each in self.body:
            ways = self.scatters[each].ways if isinstance(each, ast.For) and each in self.scatters else ()
            last.body += [spelled(f"{own} = {arrays[own]}[{self.key}]", each) for own in ways] or [each]
        block([*(each.into(arrays) for each in self.scatters.values()), last], rest)

    def counted(self, loop: ast.For) -> tuple[str, str]:
        """The name that a loop from 0 counts with, and how many passes it makes."""
        found = self.scope.counted(loop.iter)
        if found is None or ast.unparse(found[0]) != "0" or not isinstance(loop.target, ast.Name) or loop.orelse:
            raise Unkeyed
        return loop.target.id, found[1]

    def pays(self) -> ast.expr:
        """Whether one pass over the items is faster than a fold for each key."""
        target, items = self.scope.target, max(each.count for each in self.scatters.values())
        many = f"({self.count}) * ({items}) > {target.thread_slots * WORK}"
        return placed(ast.parse(f"{self.count} > {target.folded_keys} and {many}", mode="eval").body, self.loop)


class Scatter:
    """The pass over the items of `fold` that adds each to the totals of its own key.

    count: how many items there are, and `item` the name that counts them.
    known: what the names that a pass gives stand for, the key itself for one that not every pass gives.
    places: the key of an item, by its text.
    ways: how the passes change each total."""

    def __init__(self, keyed: Keyed, fold: ast.For) -> None:
        (self.item, self.count), self.fold, self.keyed = keyed.counted(fold), fold, keyed
        self.known, self.places = dict[str, ast.expr](), dict[str, ast.expr]()
        carried, self.body = exposed(fold.body, {self.item}), unskipped(fold.body)
        self.ways = {name: way_of(name, fold.body) for name in sorted(carried & assigned(fold))}
        self._check(self.body, alone=True, held=False)
        others = carried & keyed.moving - self.ways.keys() - {keyed.key}
        summed = self.ways and all(self.ways.values()) and len(self.places) == 1
        if not summed or others or any(map(_may_raise, nodes_of(fold.body))):
            raise Unkeyed

    def _asked(self, test: ast.expr) -> tuple[bool, bool]:
        """Whether an item has the key of the pass where `test` holds, and whether it has it where it does not."""
        keyed, parts = self.keyed, [*conjuncts(test)]
        for each in parts:
            match each:
                case ast.Compare(left=left, ops=[ast.Eq() | ast.NotEq() as op], comparators=[right]):
                    places = [own for key, own in ((left, right), (right, left)) if ast.unparse(key) == keyed.key]
                case _:
                    continue
            for place in (substituted(own, self.known) for own in places):
                if names(place) & keyed.moving <= {self.item} and not keyed.scope.shapes.is_real(place):
                    self.places[ast.unparse(place)] = place
                    return isinstance(op, ast.Eq), isinstance(op, ast.NotEq) and len(parts) == 1
        return False, False

    def _check(self, statements: Sequence[ast.stmt], *, alone: bool, held: bool) -> None:
        """Refuse statements that do more than to give names, and to change a total for an item of the right key.

        alone: whether every pass runs them.
        held: whether the key is known to be that of the item."""
        for each in statements:
            match each:
                case ast.If(test=test, body=body, orelse=orelse):
                    same, other = self._asked(test)
                    self._check(body, alone=False, held=held or same)
                    self._check(orelse, alone=False, held=held or other)
                case ast.Assign(targets=[ast.Name(id=name)], value=made) if held or name not in self.ways:
                    self.known[name] = substituted(made, self.known) if alone else ast.Name(self.keyed.key, LOAD)
                case ast.AugAssign(target=ast.Name(id=name)) if held:
                    self.known[name] = ast.Name(self.keyed.key, LOAD)
                case ast.Pass():
                    pass
                case _:
                    raise Unkeyed

    def into(self, arrays: Mapping[str, str]) -> ast.For:
        """The loop over the items, whose totals stand in `arrays`, each at its key."""
        (place,), key = self.places.values(), self.keyed.key
        stored = _Stored({name: arrays[name] for name in self.ways}, key)
        test = ast.parse(f"0 <= {key} and {key} < {self.keyed.count}", mode="eval").body
        body = [stored.visit(copy.deepcopy(each)) for each in self.body]
        lines = [assignment(key, place, self.fold), ast.If(test, body, [])]
        return placed(looped(self.item, f"items({self.count})", lines, self.fold), self.fold)


class _Stored(ast.NodeTransformer):
    """Puts the element at `key` of an array in place of each total."""

    def __init__(self, arrays: Mapping[str, str], key: str) -> None:
        self.arrays, self.key = arrays, key

    def visit_If(self, node: ast.If) -> ast.AST:
        """A branch that keeps the better of two values as a call that does, which all threads may make at once."""
        for name in self.arrays:
            match node:
                case ast.If(body=[ast.Assign(value=made)], orelse=[]) if way := extreme(name, node):
                    better = ast.Call(ast.Name(way, LOAD), [ast.Name(name, LOAD), made], [])
                    return self.visit(assignment(name, better, node))
        return self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> ast.expr:
        if node.id not in self.arrays:
            return node
        return ast.Subscript(ast.Name(self.arrays[node.id], LOAD), ast.Name(self.key, LOAD), node.ctx)


def _matches(test: ast.Compare) -> bool:
    """Whether a test asks whether two numbers are the same, which a sum in another order may not be."""
    sides, equal = (test.left, *test.comparators), any(isinstance(each, ast.Eq | ast.NotEq) for each in test.ops)
    return equal and not any(isinstance(each, ast.Constant) for each in sides)


def _may_raise(node: ast.AST) -> bool:
    """Whether an item may raise at `node`, for which the pass over the items would name another place."""
    match node:
        case ast.BinOp(op=ast.FloorDiv() | ast.Mod(), right=divisor):
            return not isinstance(divisor, ast.Constant)
        case ast.Call(func=function):
            return ast.unparse(function) not in SAFE and not ast.unparse(function).startswith("math.")
    return False
