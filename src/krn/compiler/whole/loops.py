import ast
from collections.abc import Sequence
from itertools import chain

from ...errors import CaptureError
from ..constants import LOAD
from .constants import ONE
from .elements import Elements
from .flow import bound_by, names
from .places import is_row, located
from .shapes import pairs

AGREE = "_krn_agree"
INDEX = "_at"
PRODUCT = """
_rows, _columns = block.tile(64, 64)
_total = zeros(_krn_acc({left}.dtype), 64, 64)
for _keys in pipelined({left}.shape[{across}], 32):
    _total += {left}{rows} @ {right}{columns}
{out}[_rows, _columns] = _total
"""
REFUSED = """
if {one} != {other}:
    raise ValueError(
        f"the lengths in `{node}` do not agree: {{{one}}} elements meet {{{other}}}, and only an axis that is written "
        "as `:1` or `None` stretches"
    )
"""


def _agreed(target: ast.expr, node: ast.expr, elements: Elements) -> list[str]:
    """The calls that name the lengths which have to agree in `node` and in the `target` that takes it."""
    place = elements.extents(target if elements.reads(target) else node)
    found = chain(elements.lined(target), elements.lined(node), pairs(place, elements.extents(node)))
    spelled = dict.fromkeys((ast.unparse(one), ast.unparse(other)) for one, other in found)
    return [f"{AGREE}({one}, {other}, {ast.unparse(node)!r})" for one, other in spelled if one != other]


def _axes(target: ast.expr, node: ast.expr, elements: Elements) -> tuple[dict[str, str], dict[str, ast.expr]]:
    """The extent and the place of each index of `target`: its name, or a row for a running total.

    A new array has the shape of `node`."""
    spelled = _spelled(target if elements.reads(target) else node, elements)
    if len(elements.extents(node)) > len(spelled):
        raise CaptureError(None, f"`{ast.unparse(node)}` has more axes than `{ast.unparse(target)}`, which takes it")
    along = None if (axis := elements.scanned(node)) is None else len(spelled) + axis
    extents = {f"{INDEX}{axis}": extent for axis, extent in enumerate(spelled)}
    return extents, {name: ast.Slice() if at == along else ast.Name(name, LOAD) for at, name in enumerate(extents)}


def _like(node: ast.expr, elements: Elements) -> str | None:
    """An array that `node` reads and that has its extents, None where none does."""
    extents = _spelled(node, elements)
    return next((name for name in elements.sources(node) if _spelled(ast.Name(name), elements) == extents), None)


def _nested(node: ast.expr, elements: Elements, indexes: Sequence[str]) -> tuple[list[str], list[str], list[str]]:
    """The indexes of the loop over `items`, then the reductions before that loop and those at its start.

    A reduction runs once for each choice of the indexes that it names, so these are the outer ones."""
    held = [(names(ast.parse(made)) & {*indexes}, f"{local} = {made}") for made, local in elements.held.items()]
    outer = next((used for used, _ in held if used), {*indexes})
    if any(used and used != outer for used, _ in held):
        raise CaptureError(
            None, f"`{ast.unparse(node)}` reduces along two axes: return each alone, or write the loops with `items`"
        )
    before = [line for used, line in held if indexes and not used]
    return [name for name in indexes if name in outer], before, [line for used, line in held if used or not indexes]


def _product(target: ast.expr, node: ast.expr, elements: Elements) -> list[str]:
    """The lines that multiply two matrices into a whole array, tile by tile, none for anything else.

    Either matrix may be a transpose."""
    whole = isinstance(target, ast.Subscript) and ast.unparse(target.slice) == ":"
    match target.value if whole else target, node:
        case ast.Name(id=out), ast.BinOp(left=left, op=ast.MatMult(), right=right):
            (one, turned), (other, crossed) = (
                (each.value, True) if isinstance(each, ast.Attribute) and each.attr == "T" else (each, False)
                for each in (left, right)
            )
        case _:
            return []
    if not all(isinstance(each, ast.Name) and len(elements.extents(each)) == 2 for each in (one, other)):
        return []
    text = PRODUCT.format(
        out=out,
        left=ast.unparse(one),
        right=ast.unparse(other),
        across=0 if turned else 1,
        rows="[_keys, _rows].T" if turned else "[_rows, _keys]",
        columns="[_columns, _keys].T" if crossed else "[_keys, _columns]",
    )
    return text.splitlines()


def _spelled(node: ast.expr, elements: Elements) -> list[str]:
    """The extents of `node` as source."""
    return [ast.unparse(extent) for extent in elements.extents(node)]


def _stored(
    target: ast.expr, node: ast.expr, elements: Elements, update: ast.operator | None, places: Sequence[ast.expr]
) -> str:
    """The statement that stores the element of `node` at `places` into that of `target`, or updates it."""
    known, extents = elements.reads(target), _spelled(node, elements)
    place = elements.at(target, places) if known else ast.Subscript(target, ast.Tuple([*places], LOAD), LOAD)
    whole = update is None and ONE not in extents and len(extents) == len(places)
    alike = whole or elements.scanned(node) is not None
    element = elements.at(node, places) if alike else elements.lined_up(node, places)
    return f"{ast.unparse(place)} = {ast.unparse(ast.BinOp(place, update, element) if update else element)}"


def allocated(out: str, node: ast.expr, elements: Elements) -> str:
    """The statement that allocates `out` for `node`; its first store gives a type that is not known here."""
    extents = f"({', '.join(_spelled(node, elements))},)"
    if (dtype := elements.dtype(node)) is None:
        return f"{out} = empty({extents})"
    if (like := _like(node, elements)) is not None:
        return f"{out} = empty_like({like}, dtype={dtype})"
    return f"{out} = empty({extents}, dtype={dtype})"


def filled(target: ast.expr, node: ast.expr, elements: Elements, update: ast.operator | None = None) -> list[str]:
    """The loops that store the elements of `node` into those of `target`, or that update them.

    The target is a new array or a view of one of the kernel's, as `out[1:-1]`. A reduction inside `node` is computed
    once for each row that uses it, before the loop over the row. A running total takes whole rows, and one loop goes
    over them."""
    checks = _agreed(target, node, elements)
    if update is None and (product := _product(target, node, elements)):
        return [*checks, *product]
    extents, places = _axes(target, node, elements)
    store = _stored(target, node, elements, update, [*places.values()])
    indexes = [name for name, place in places.items() if not is_row(place)]
    outer, before, within = _nested(node, elements, indexes)
    counts = ", ".join(extents[name] for name in outer) or "1"
    if outer == [*extents] and elements.scanned(node) is None:
        counts = _like(target if elements.reads(target) else node, elements) or counts
    nest = [*(f"for {name} in range({extents[name]}):" for name in indexes if name not in outer), store]
    body = [*within, *(f"{'    ' * depth}{line}" for depth, line in enumerate(nest))]
    return [*checks, *before, f"for {', '.join(outer) or INDEX} in items({counts}):", *(f"    {line}" for line in body)]


class Agreements(ast.NodeTransformer):
    """Takes the lengths that have to agree out of a kernel, whose launch checks each pair of them once.

    checks: the statement that refuses a launch where the two lengths of a pair are not the same."""

    def __init__(self, place: ast.AST) -> None:
        self.checks: dict[tuple[str, str], ast.stmt] = {}
        self.place = place

    def hoisted(self, body: Sequence[ast.stmt]) -> list[ast.stmt]:
        """`body` with the checks of the lengths that it named, as soon as the names in them are there."""
        kept = [statement for each in body if (statement := self.visit(each)) is not None]
        checks = [*self.checks.values()]
        read = names(ast.Module(checks, []))
        start = max((place for place, each in enumerate(kept, 1) if bound_by(each) & read), default=0)
        return [*kept[:start], *checks, *kept[start:]]

    def visit_Expr(self, node: ast.Expr) -> ast.AST | None:
        match node.value:
            case ast.Call(func=ast.Name(id=name), args=[first, second, ast.Constant(value=str(shown))]) if (
                name == AGREE
            ):
                one, other = ast.unparse(first), ast.unparse(second)
                text = REFUSED.format(one=one, other=other, node=shown.translate({123: "{{", 125: "}}", 34: "'"}))
                self.checks.setdefault((one, other), located(ast.parse(text).body[0], self.place))
                return None
        return node
