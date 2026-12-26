import ast
import copy
from collections.abc import Collection, Mapping, Sequence

from ..constants import LOAD
from ..whole.flow import bound_by, exposed, is_read, names, nodes_of
from ..whole.items import ItemLoops
from .constants import MADE
from .syntax import assigned, assignment, fold_of, leaving, looped, spelled
from .writer import Writer

FOLDS = frozenset({"max", "min", "sum"})


def _extreme(name: str, node: ast.If) -> str:
    """`max` for `if x > name: name = x` and `min` for the other way round, nothing for any other branch."""
    match node:
        case ast.If(
            test=ast.Compare(left=left, ops=[ast.Gt() | ast.GtE() | ast.Lt() | ast.LtE() as op], comparators=[right]),
            body=[ast.Assign(value=new)],
        ) if {ast.unparse(left), ast.unparse(right)} == {name, ast.unparse(new)}:
            return "max" if isinstance(op, ast.Gt | ast.GtE) == (ast.unparse(right) == name) else "min"
    return ""


def _joined(name: str, made: ast.expr) -> str:
    """The way in which `made` joins `name` and another value, nothing where it does more with the name."""
    match made:
        case ast.Call(func=ast.Name(id="max" | "min" as way), args=[left, right], keywords=[]):
            pass
        case ast.BinOp(left=left, op=ast.Add(), right=right):
            way = "sum"
        case _:
            return ""
    others = [each for each in (left, right) if ast.unparse(each) != name]
    return way if len(others) == 1 and name not in names(others[0]) else ""


def _unskipped(body: Sequence[ast.stmt]) -> list[ast.stmt]:
    """`body` with what follows an `if` that ends in `continue` under its other branch."""
    for place, each in enumerate(body, 1):
        match each:
            case ast.If(test=test, body=[*skipped, ast.Continue()], orelse=orelse):
                other = [*orelse, *_unskipped(body[place:])]
                branch = ast.If(test, skipped or [ast.copy_location(ast.Pass(), each)], other)
                return [*body[: place - 1], ast.copy_location(branch, each)]
    return [*body]


def _way_of(name: str, body: Sequence[ast.stmt]) -> str:
    """How the passes of a loop change a number: `sum`, `max` or `min`, nothing where their order counts."""
    found, chosen = {""} if is_read(name, body) else set[str](), set[ast.stmt]()
    for each in nodes_of(body):
        match each:
            case ast.If(test=ast.Compare(ops=[_]), body=[ast.Assign() as own], orelse=[]) if bound_by(own) == {name}:
                found.add(_extreme(name, each))
                chosen.add(own)
            case ast.If(test=test) if name in names(test):
                found.add("")
            case ast.AugAssign(target=ast.Name(id=target), op=op, value=change) if target == name:
                found.add("sum" if isinstance(op, ast.Add | ast.Sub) and name not in names(change) else "")
            case ast.Assign(targets=[ast.Name(id=target)], value=made) if target == name and each not in chosen:
                found.add(_joined(name, made))
    return found.pop() if len(found) == 1 else ""


class _Replaced(ast.NodeTransformer):
    """Writes other expressions in place of the calls of the same text."""

    def __init__(self, found: Mapping[str, ast.expr]) -> None:
        self.found = found

    def visit_Call(self, node: ast.Call) -> ast.AST:
        return self.found.get(ast.unparse(node)) or self.generic_visit(node)


class Folds:
    """Makes each number that a kernel folds over whole arrays by steps of its own.

    A step folds each row of an array, or the passes of an inner loop, and the next one folds what the rows gave.

    found: the name of each value that a step made for the statement at hand, by its text."""

    def __init__(self, writer: Writer) -> None:
        self.scope, self.writer = writer.scope, writer
        self.found: dict[str, str] = {}

    def _by_rows(self, node: ast.Call, statement: ast.stmt) -> ast.expr | None:
        """The fold of a generator over two ranges as that of an array of folds, one of each row."""
        match node:
            case ast.Call(
                func=ast.Name(id=fold), args=[ast.GeneratorExp(elt=inner, generators=loops)], keywords=[]
            ) if fold in FOLDS:
                first, *others = loops
            case _:
                return None
        inside = {name for each in loops for name in names(each.target)}
        uneven = fold != "sum" and any(each.ifs or names(each.iter) & inside for each in others)
        whole = isinstance(first.target, ast.Name) and not (first.ifs or uneven)
        counted = self.scope.counted(first.iter) if whole else None
        if counted is None or not (others or self.scope.goes_over(inner)):
            return None
        if others:
            inner = ast.Call(ast.Name(fold, LOAD), [ast.GeneratorExp(inner, others)], [])
        body = [assignment(MADE, inner, statement)]
        (rows,) = self.writer.rows(ast.unparse(first.target), counted, body, [MADE], statement)
        return fold_of(ast.Name(rows, LOAD), fold, node)

    def _made(self, node: ast.expr, statement: ast.stmt) -> ast.expr:
        """The name of what `node` computes, an array of rows or one number, made by a step of its own."""
        if (text := ast.unparse(node)) not in self.found:
            rows = self.scope.shapes.extents(node)
            name = self.found[text] = self.writer.name("rows" if rows else "fold")
            if rows:
                self.writer.make(name, node, statement, [statement])
            else:
                self.writer.folds = True
                self.writer.numbers([name], [assignment(name, node, statement)], [statement])
        return ast.copy_location(ast.Name(self.found[text], LOAD), node)

    def _nested(self, statement: ast.For) -> ast.For:
        """A loop over the two axes of `items` as a loop over the first with a plain loop over the second."""
        match statement:
            case ast.For(target=ast.Tuple(elts=[ast.Name(id=outer), ast.Name(id=inner)]), iter=ast.Call(args=counts)):
                texts = [*map(ast.unparse, counts)]
                if len(texts) == 1 and texts[0] in self.scope.arrays:
                    texts = [f"{texts[0]}.shape[{axis}]" for axis in range(2)]
                if len(texts) == 2:
                    row = looped(inner, f"range({texts[1]})", statement.body, statement)
                    return looped(outer, f"items({texts[0]})", [row], statement)
        return statement

    def _passes(
        self, statement: ast.For, ways: Mapping[str, str], counted: tuple[ast.expr, str] | None
    ) -> list[ast.stmt]:
        """What folds the passes of a loop: folds of what its rows gave, or the loop itself for one thread."""
        if counted is None:
            return [statement]
        index = ast.unparse(statement.target)
        if not isinstance(statement.target, ast.Name) or not any(map(self.scope.goes_over, statement.body)):
            parallel = self.scope.is_parallel(statement.iter)
            return [looped(index, f"range({counted[1]})", statement.body, statement) if parallel else statement]
        body = [*self._starts(ways, statement), *_unskipped(statement.body)]
        rows = zip(ways.items(), self.writer.rows(index, counted, body, ways, statement), strict=True)
        joined = (
            f"{name} = {name} + {row}.sum()" if way == "sum" else f"{name} = {way}({name}, {row}.{way}())"
            for (name, way), row in rows
        )
        return [spelled(each, statement) for each in joined]

    def _starts(self, ways: Mapping[str, str], statement: ast.stmt) -> list[ast.stmt]:
        """What gives each row its first numbers.

        They are the ones so far, or zeros for sums, floats where the program starts the sum from one."""
        floats, starts = set[str](), list[ast.stmt]()
        for each in self.scope.light:
            match each:
                case ast.Assign(value=ast.Constant(value=float())):
                    floats |= assigned(each)
        for position, (name, way) in enumerate(ways.items()):
            start = "0.0" if name in floats else "0"
            if way != "sum":
                start = self.writer.name("start")
                self.scope.light = [*self.scope.light, spelled(f"{start} = {name}", statement)]
            place = ast.copy_location(ast.Pass(), statement)
            place.col_offset += position
            starts.append(spelled(f"{name} = {start}", place))
        return starts

    def _whole(self, node: ast.Call, statement: ast.stmt, inner: Collection[str]) -> ast.expr | None:
        """A reduction to one number as the fold of the last array that steps make for it."""
        extents = self.scope.shapes.extents
        if not names(node).isdisjoint(inner):
            return None
        if (reduced := self.scope.shapes.reduced(node)) is None or extents(node):
            return self._by_rows(node, statement)
        source, fold = self.folded(reduced[0], statement, inner, alone=False), ast.unparse(node.func).rpartition(".")[2]
        while (rank := len(extents(source))) > 1 and fold in FOLDS | {"mean"}:
            source = self._made(fold_of(source, fold, node, rank - 1), statement)
        return fold_of(source, fold, node)

    def folded[N: ast.AST](
        self, node: N, statement: ast.stmt, inner: Collection[str] = (), *, alone: bool
    ) -> N | ast.expr:
        """`node` with each reduction of a whole array to one number made by a step before it.

        inner: the names that loops around the node bind, which no step before it knows.
        alone: whether the node is computed once, so that it may fold rows itself."""
        if isinstance(node, ast.GeneratorExp | ast.ListComp):
            inner = {*inner, *(name for each in node.generators for name in names(each.target))}
            alone = False
        elif isinstance(node, ast.Call) and (whole := self._whole(node, statement, inner)) is not None:
            return whole if alone else self._made(whole, statement)
        alone = alone and not (isinstance(node, ast.expr) and self.scope.shapes.extents(node))
        node = copy.copy(node)
        for field, held in ast.iter_fields(node):
            made = [
                self.folded(each, statement, inner, alone=alone) if isinstance(each, ast.expr | ast.keyword) else each
                for each in (held if isinstance(held, list) else [held])
            ]
            setattr(node, field, made if isinstance(held, list) else made[0])
        return node

    def lifted(self, statement: ast.For) -> ast.For:
        """A loop with the reductions that are the same in each of its passes made before it."""
        inner = names(statement, ast.Store) | self.scope.stored(statement)
        loop, shapes = copy.copy(statement), self.scope.shapes
        loop.body = []
        for own in statement.body:
            free = (each for each in ast.walk(own) if isinstance(each, ast.Call) and names(each).isdisjoint(inner))
            found = {
                ast.unparse(each): self.folded(each, own, alone=False)
                for each in free
                if shapes.reduced(each) is not None and not shapes.extents(each)
            }
            loop.body.append(_Replaced(found).visit(copy.deepcopy(own)) if found else own)
        return loop

    def loop(self, statement: ast.For, kept: Sequence[str], rest: Sequence[ast.stmt], *, parallel: bool) -> None:
        """Add a loop that keeps numbers for later, as folds of its rows where the order allows it."""
        scope, writer = self.scope, self.writer
        ways = {name: _way_of(name, statement.body) for name in kept}
        carried = exposed(statement.body, names(statement.target)) & assigned(statement)
        broken = any(isinstance(end, ast.Break) for each in statement.body for end in leaving(each))
        free = not broken and carried <= {*kept} and all(ways.values()) and not scope.stored(statement)
        if parallel and not free:
            ItemLoops(scope.module, scope.arrays, ()).refuse_carried(statement, rest)
        writer.folds = True
        statement = self._nested(statement) if parallel else statement
        counted = scope.counted(statement.iter) if free else None
        writer.numbers(kept, self._passes(statement, ways, counted), rest)
