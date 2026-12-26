import ast
from collections.abc import Mapping

from ...errors import CaptureError
from ..ir import TensorType
from ..views import root
from .elements import Elements
from .flow import names
from .loops import filled
from .places import axes_of, integer, is_literal


def _is_apart(one: ast.expr, other: ast.expr) -> bool:
    """Whether two views of an array are the same or share no element, as the rows `x[0]` and `x[1]`."""
    if ast.unparse(one) == ast.unparse(other):
        return True
    if (mine := _view(one)) is None or (yours := _view(other)) is None:
        return False
    places = [(integer(each), integer(taken)) for each, taken in zip(mine[1], yours[1], strict=False)]
    return any(a is not None and b is not None and a != b and min(a, b) >= 0 for a, b in places)


def _is_claimed(target: ast.expr, node: ast.expr, elements: Elements, update: ast.operator | None) -> bool:
    """Whether a store into `target` is one over whole arrays, and not one that a thread makes by itself."""
    if (view := _view(target)) is None or (update is not None and view[0] not in elements.arrays):
        return False
    out, taken = view
    whole = elements.takes(node) or elements.views(node)
    if out not in elements.arrays:
        return whole and [*map(ast.unparse, taken)] == [":"]
    if not elements.extents(target):
        return elements.is_number(node)
    return whole or not taken or _is_number(node) or elements.is_number(node)


def _is_number(node: ast.expr) -> bool:
    """Whether a store gives every element one number: a literal, or an element at a literal place."""
    if isinstance(node, ast.Subscript):
        return _view(node) is not None
    try:
        return isinstance(ast.literal_eval(node), int | float)
    except ValueError:
        return False


def _view(node: ast.expr) -> tuple[str, list[ast.expr]] | None:
    """The array that a view spelled in literals is of, and what it takes of each axis.

    None for anything else. A view of a view takes its whole self, since no other view is known to be apart from it."""
    match node:
        case ast.Name(id=name):
            return name, []
        case ast.Subscript(slice=picked) if not all(map(is_literal, axes_of(picked, 0))):
            return None
        case ast.Subscript(value=ast.Name(id=name), slice=picked):
            return name, axes_of(picked, 0)
        case ast.Subscript(value=inner) | ast.Attribute(value=inner, attr="T") if (view := _view(inner)) is not None:
            return view[0], [node]
    return None


def stored(statement: ast.Assign | ast.AugAssign, arrays: Mapping[str, TensorType], *, beside: bool) -> list[str]:
    """The loops that a store into an array or a view of one stands for, none for any other statement.

    That is an update as `x *= 2` or `out[1:-1] += y`, or a store as `out[:] = x * 2`, `out[0] = y` or `out[:] = 0`."""
    node, elements = statement.value, Elements(arrays, beside=beside)
    update = statement.op if isinstance(statement, ast.AugAssign) else None
    target, *others = [statement.target] if isinstance(statement, ast.AugAssign) else statement.targets
    names_it = update is None and not isinstance(target, ast.Subscript)
    if others or names_it or isinstance(update, ast.MatMult) or not _is_claimed(target, node, elements, update):
        return []
    out = root(target)
    elements.beside |= out in arrays and not elements.extents(target)
    views = [each for each in ast.walk(node) if isinstance(each, ast.expr) and elements.moves(each)]
    if any(out in names(each) and not _is_apart(each, target) for each in views):
        raise CaptureError(None, f"`{ast.unparse(statement)}` reads other elements of `{out}` than the one it writes")
    return filled(target if out in arrays else ast.Name(out), node, elements, update)
