import ast
import contextlib
import copy
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence

from ...errors import CaptureError
from ..comprehension import substituted
from ..constants import LOAD, REDUCTIONS
from ..ir import TensorType
from ..source import Module
from ..views import uses
from .elements import Elements, source_places
from .flow import names
from .items import runs_items
from .places import expression, is_row
from .shapes import Extents, Reduced


class Rows(Elements):
    """What a pass of a loop over `items` takes of whole arrays: one element, one row, or a fold along an axis.

    named: what each local row of the pass was computed from. An element of one is computed again, and a fold of one
    reads the row itself."""

    def __init__(self, arrays: Mapping[str, TensorType], named: Mapping[str, ast.expr]) -> None:
        super().__init__(arrays, beside=True)
        self.named = named

    def _origin(self, node: ast.AST) -> ast.expr | None:
        """What a local row was computed from, None for any other expression."""
        return self.named.get(node.id) if isinstance(node, ast.Name) else None

    def _reduction(self, node: ast.Call, reduced: Reduced, index: Sequence[ast.expr]) -> ast.expr:
        """The fold of whole rows along one axis after another, which the pass computes once."""
        source, axes, keeps = reduced
        if self._origin(source) is not None and not index:
            return copy.deepcopy(node)
        if not any(map(is_row, index)):
            return super()._reduction(node, reduced, index)
        name = ast.unparse(node.func).rpartition(".")[2]
        places = source_places(reduced, len(self.extents(source)), index, ast.Slice())
        row = self._summand(source, name, self.at(source, places))
        for axis in reversed(axes):
            kept = [ast.keyword("keepdims", ast.Constant(value=True))] if keeps and is_row(index[axis]) else []
            row = ast.Call(ast.Attribute(row, name, LOAD), [ast.Constant(sum(map(is_row, places[:axis])))], kept)
        return row

    def at(self, node: ast.expr, index: Sequence[ast.expr]) -> ast.expr:
        if (origin := self._origin(node)) is None:
            return super().at(node, index)
        return node if [*map(ast.unparse, index)] == [":"] else self.at(origin, index)

    def extents(self, node: ast.expr) -> Extents:
        return super().extents(self._origin(node) or node)

    def is_real(self, node: ast.expr) -> bool:
        return super().is_real(self._origin(node) or node)

    def shifts(self, node: ast.AST) -> bool:
        origins = [origin for each in ast.walk(node) if (origin := self._origin(each)) is not None]
        return super().shifts(node) or any(map(self.shifts, origins))

    def sources(self, node: ast.AST, *, places: bool = True) -> Iterator[str]:
        yield from super().sources(self._origin(node) or node, places=places)

    def taken(self, node: ast.expr) -> ast.expr | None:
        """The row or the element that `node` is, None where it has more axes or reads no array."""
        rank = len(self.extents(node))
        if rank > 1 or not self.reads(node):
            return None
        made = self.at(node, [ast.Slice()] * rank)
        while self.held:
            made = substituted(made, {local: expression(text) for text, local in self.held.items()})
            self.held = {text: local for text, local in self.held.items() if local in names(made)}
        return ast.fix_missing_locations(ast.copy_location(made, node))


class Picks(ast.NodeTransformer):
    """Writes what a loop over `items` takes of whole arrays as the rows and elements that a thread reads.

    `((table - x[i]) ** 2).sum(1)` folds the rows of a table that each pass reads whole, `a.T[i]` is a column, and an
    element of a local row, as `scores[j]`, is that element of what the row was computed from."""

    def __init__(self, fn: ast.FunctionDef, module: Module, arrays: Mapping[str, TensorType]) -> None:
        stored = [each for each in ast.walk(fn) if isinstance(each, ast.Name) and isinstance(each.ctx, ast.Store)]
        self.arrays, self.module = arrays, module
        self.assigned = Counter(each.id for each in stored)
        self.changed = uses(fn).changed
        self.inside = False
        self.matrices = {name for name, kind in arrays.items() if kind.rank > 1}
        self.named: dict[str, ast.expr] = {}

    def _is_picked(self, node: ast.expr) -> bool:
        """Whether `node` is an element of a view, or takes rows in a pass, so that it is written out."""
        elements = Elements(self.arrays)
        match node:
            case ast.Subscript(value=ast.Subscript() | ast.Attribute() as view) if elements.views(view):
                if elements.is_whole(node) and not elements.extents(node):
                    return True
            case ast.Subscript(value=ast.Name(id=name), ctx=ast.Load()) if self.inside and name in self.named:
                return True
        return self.inside and (any(map(self._needs_rows, ast.walk(node))) or elements.is_number(node))

    def _needs_rows(self, node: ast.AST) -> bool:
        """Whether a node takes a whole matrix, or views a view, so that a thread needs the rows of it."""
        taken = [*ast.iter_child_nodes(node)]
        match node:
            case ast.Subscript(value=ast.Subscript() | ast.Attribute(attr="T")):
                return True
            case ast.Subscript() | ast.Attribute() | ast.BinOp(op=ast.MatMult()):
                return False
            case ast.Call(func=ast.Attribute(value=source, attr=name)) if name in REDUCTIONS and len(taken) > 1:
                taken.append(source)
        return any(isinstance(each, ast.Name) and each.id in self.matrices for each in taken)

    def visit(self, node: ast.AST) -> ast.AST:
        made: ast.expr | None = None
        if isinstance(node, ast.expr) and self._is_picked(node):
            with contextlib.suppress(CaptureError):
                made = Rows(self.arrays, self.named).taken(node)
        if isinstance(made, ast.Subscript) and isinstance(node, ast.Subscript):
            made.ctx = node.ctx
        return super().visit(node) if made is None else made

    def visit_Assign(self, node: ast.Assign) -> ast.AST:
        match node:
            case ast.Assign(targets=[ast.Name(id=name)], value=held) if (
                self.inside and self.assigned[name] == 1 and not isinstance(held, ast.Subscript)
            ):
                reads = names(held)
                if self.changed.isdisjoint(reads) and all(self.assigned[each] < 2 for each in reads):
                    self.named[name] = copy.deepcopy(held)
        return self.generic_visit(node)

    def visit_For(self, node: ast.For) -> ast.AST:
        """Its body, where a loop over `items` is one whose passes each take rows."""
        before = self.inside
        self.inside |= runs_items(node, self.module)
        self.generic_visit(node)
        self.inside = before
        return node
