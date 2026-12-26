import ast
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence

from ...errors import CaptureError
from ..comprehension import substituted
from ..constants import LOAD
from ..ir import TensorType
from ..views import root, uses
from .flow import nodes_of
from .shapes import Shapes


def _shown(name: str, view: ast.expr, statements: Sequence[ast.stmt]) -> list[ast.stmt]:
    """`statements` with `view` for `name`, where `name += 1` changes each element of the view."""
    for each in nodes_of(statements):
        if isinstance(each, ast.AugAssign) and ast.unparse(each.target) == name:
            each.target = ast.Subscript(ast.Name(name, LOAD), ast.Slice(), ast.Store())
    return [substituted(each, {name: view}) for each in statements]


def _spelled(statements: Iterable[ast.stmt], context: type[ast.expr_context] = ast.expr_context) -> Counter[str]:
    """How often `statements` spell each name, or only how often they store or load it."""
    named = [each for each in nodes_of(statements) if isinstance(each, ast.Name)]
    return Counter(each.id for each in named if isinstance(each.ctx, context))


class Windows(ast.NodeTransformer):
    """Writes a name for a window of an array that the kernel changes as the window itself, which shows each change.

    `y = x[1:]` is a view in Python, and a thread that loads it by its name keeps what was there before."""

    def __init__(self, fn: ast.FunctionDef, arrays: Mapping[str, TensorType]) -> None:
        self.shapes, self.spelled, self.uses = Shapes(arrays), _spelled(fn.body), uses(fn)

    def _apart(self, statement: ast.stmt) -> list[ast.stmt]:
        """`b, c = x[1:], x[:-1]` as a statement a name, where a value is a view and none reads the names."""
        match statement:
            case ast.Assign(targets=[ast.Tuple(names)], value=ast.Tuple(values)) if any(map(self.shapes.views, values)):
                named = {each.id for each in names if isinstance(each, ast.Name)}
                if len(named) == len(names) == len(values) and named.isdisjoint(_spelled(map(ast.Expr, values))):
                    pairs = zip(names, values, strict=True)
                    return [ast.copy_location(ast.Assign([name], value), statement) for name, value in pairs]
        return [statement]

    def _has_axes(self, view: ast.expr) -> bool:
        """Whether a view keeps an axis, and is not one element, which a name copies."""
        try:
            return bool(self.shapes.extents(view))
        except CaptureError:
            return any(isinstance(each, ast.Slice) for each in ast.walk(view))

    def _is_shown(self, name: str, view: ast.expr, rest: Sequence[ast.stmt]) -> bool:
        """Whether `view` can stand for `name` in `rest`, all that uses it, and shows a change there."""
        if not self.shapes.views(view) or root(view) not in self.uses.changed or name in self.uses.stepped:
            return False
        used, stored = _spelled(rest)[name], _spelled(rest, ast.Store)
        alone = 0 < used == self.spelled[name] - 1 and stored.pop(name, 0) == self.uses.added.get(name, 0)
        turned = any(isinstance(each, ast.Attribute) and each.attr == "T" for each in ast.walk(view))
        moved = (turned or self.shapes.shifts(view)) and self._has_axes(view)
        return alone and moved and stored.keys().isdisjoint(_spelled([ast.Expr(view)]))

    def _written(self, body: list[ast.stmt]) -> list[ast.stmt]:
        """`body` with the names in it written out, one after another."""
        body = [each for statement in body for each in self._apart(statement)]
        for place, statement in enumerate(body, 1):
            match statement, body[place:]:
                case ast.Assign(targets=[ast.Name(id=name)], value=view), rest if self._is_shown(name, view, rest):
                    return [*body[: place - 1], *self._written(_shown(name, view, rest))]
        return body

    def generic_visit(self, node: ast.AST) -> ast.AST:
        match node:
            case ast.For() | ast.If() | ast.While():
                node.body, node.orelse = self._written(node.body), self._written(node.orelse)
            case ast.FunctionDef():
                node.body = self._written(node.body)
        return super().generic_visit(node)
