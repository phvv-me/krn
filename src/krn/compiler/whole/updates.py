import ast
from collections.abc import Mapping

from ...frontend.atomic import AtomicOp

CHANGES: Mapping[type[ast.operator], AtomicOp] = {
    ast.Add: AtomicOp.ADD,
    ast.BitAnd: AtomicOp.AND,
    ast.BitOr: AtomicOp.OR,
    ast.BitXor: AtomicOp.XOR,
    ast.Sub: AtomicOp.SUB,
}
EXTREMES = {"max": AtomicOp.MAX, "min": AtomicOp.MIN}


def changed(target: ast.Subscript, value: ast.expr) -> tuple[AtomicOp | None, ast.expr] | None:
    """How a store changes the element it stores into, `out[k] = out[k] + v`, and by what.

    None where `value` does not read that element, and no operation where no single one stands for the change."""
    place = ast.unparse(target)

    def reads(node: ast.expr) -> bool:
        return any(isinstance(each, ast.Subscript) and ast.unparse(each) == place for each in ast.walk(node))

    if not reads(value):
        return None
    operation: AtomicOp | None = None
    sides: list[tuple[ast.expr, ast.expr]] = []
    match value:
        case ast.BinOp(left=left, op=made, right=right):
            operation, sides = CHANGES.get(type(made)), [(left, right)]
            sides += [] if isinstance(made, ast.Sub) else [(right, left)]
        case ast.Call(func=ast.Name(id="max" | "min" as name), args=[left, right], keywords=[]):
            operation, sides = EXTREMES[name], [(left, right), (right, left)]
        case ast.Call(func=ast.Attribute(attr="fma"), args=[one, two, total], keywords=[]):
            operation = AtomicOp.ADD
            sides.append((total, ast.copy_location(ast.BinOp(one, ast.Mult(), two), value)))
    changes = [other for one, other in sides if operation and ast.unparse(one) == place and not reads(other)]
    return (operation, changes[0]) if changes else (None, value)
