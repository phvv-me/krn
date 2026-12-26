import ast
import copy
from collections.abc import Mapping

INDEX, OUT = "_at", "_mapped"


class _Substitute(ast.NodeTransformer):
    """Replace each load of a name with a copy of its value."""

    def __init__(self, values: Mapping[str, ast.expr]) -> None:
        self.values = values

    def visit_Name(self, node: ast.Name) -> ast.expr:
        loaded = isinstance(node.ctx, ast.Load) and node.id in self.values
        return copy.deepcopy(self.values[node.id]) if loaded else node


def renamed(generator: ast.GeneratorExp, names: Mapping[str, str]) -> ast.GeneratorExp:
    """A copy of a generator that spells `names` otherwise, but for what it goes over first."""
    inside = copy.deepcopy(generator)
    for each in ast.walk(inside):
        if isinstance(each, ast.Name):
            each.id = names.get(each.id, each.id)
    inside.generators[0].iter = generator.generators[0].iter
    return inside


def substituted[N: ast.AST](node: N, values: Mapping[str, ast.expr]) -> N:
    """A copy of `node` in which each name of `values` that it loads is written out."""
    return _Substitute(values).visit(copy.deepcopy(node))
