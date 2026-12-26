import ast
import copy
from collections.abc import Mapping

from ..constants import COMPOSED, LOAD
from ..ir import TensorType
from .places import binary
from .shapes import Shapes


def spread(node: ast.Call, source: ast.expr, name: str) -> ast.expr:
    """`x.var(axis)`, `x.std(axis)`, `x.any(axis)` and `x.all(axis)` as means and counts.

    A variance is the mean of the squared distances from the mean, and `any` holds where something is not 0."""
    made, zero = source, ast.Constant(0)
    if name in {"all", "any"}:
        found = ast.Compare(source, [ast.Eq() if name == "all" else ast.NotEq()], [zero])
        count = ast.Call(ast.Attribute(found, "sum", LOAD), node.args, node.keywords)
        made = ast.Compare(count, [ast.Eq() if name == "all" else ast.Gt()], [zero])
    else:
        named = [each for each in node.keywords if each.arg != "keepdims"]
        keeps = [ast.keyword("keepdims", ast.Constant(value=True))] if node.args or named else []
        center = ast.Call(ast.Attribute(source, "mean", LOAD), node.args[:1], [*named, *keeps])
        apart = ast.BinOp(ast.BinOp(source, ast.Sub(), center), ast.Pow(), ast.Constant(2))
        made = ast.Call(ast.Attribute(apart, "mean", LOAD), node.args, node.keywords)
        made = made if name == "var" else ast.BinOp(made, ast.Pow(), ast.Constant(0.5))
    return ast.fix_missing_locations(ast.copy_location(made, node))


class Spreads(ast.NodeTransformer):
    """Writes `x.var(axis)`, `x.any(axis)`, `x.size` and their like of whole arrays as what they are made of."""

    def __init__(self, arrays: Mapping[str, TensorType]) -> None:
        self.shapes = Shapes(arrays)

    def visit_Attribute(self, node: ast.Attribute) -> ast.AST:
        self.generic_visit(node)
        if node.attr != "size" or not self.shapes.views(node.value):
            return node
        size: ast.expr = ast.Constant(1)
        for extent in self.shapes.extents(node.value):
            size = binary(size, ast.Mult(), extent)
        return ast.fix_missing_locations(ast.copy_location(size, node))

    def visit_Call(self, node: ast.Call) -> ast.AST:
        self.generic_visit(node)
        match node.func:
            case ast.Attribute(value=source, attr=name) if name in COMPOSED and (
                self.shapes.takes(source) or self.shapes.views(source)
            ):
                return spread(node, source, name)
        return node

    def written(self, fn: ast.FunctionDef) -> ast.FunctionDef:
        """`fn` with these written out, or itself where it names none."""
        named = {each.attr for each in ast.walk(fn) if isinstance(each, ast.Attribute)}
        return self.visit(copy.deepcopy(fn)) if named & (COMPOSED | {"size"}) else fn
