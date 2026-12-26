"""The arithmetic of places and extents as syntax trees, and what a subscript takes of an axis."""

import ast
import operator
from collections.abc import Callable, Mapping

from ..._internals.dataclass import value
from ...errors import CaptureError
from ..constants import LOAD
from ..source import slice_args
from .constants import REFUSED_VIEW

COMPUTED: Mapping[type[ast.operator], Callable[[int, int], int]] = {
    ast.Add: operator.add,
    ast.FloorDiv: operator.floordiv,
    ast.Mult: operator.mul,
    ast.Sub: operator.sub,
}
LONG = 1 << 30
NEUTRAL: Mapping[type[ast.operator], int] = {ast.Add: 0, ast.FloorDiv: 1, ast.Mult: 1, ast.Sub: 0}
SIGNS = (ast.Sub(), ast.Add())


def axes_of(index: ast.expr, rank: int) -> list[ast.expr]:
    """What a subscript takes of each axis; an axis it does not name is taken whole, and `None` adds one."""
    named = slice_args(index)
    dots = next((at for at, each in enumerate(named) if isinstance(each, ast.Constant) and each.value is ...), None)
    before, after = (named, []) if dots is None else (named[:dots], named[dots + 1 :])
    left = rank - sum(not is_new(each) for each in (*before, *after))
    return [*before, *(ast.Slice() for _ in range(left)), *after]


def binary(left: ast.expr, made: ast.operator, right: ast.expr) -> ast.expr:
    """The arithmetic of two places or extents without what literals settle, as `i` for `0 + i`."""
    match left, made, right:
        case ast.Constant(value=int(one)), _, ast.Constant(value=int(other)):
            return ast.Constant(COMPUTED[type(made)](one, other))
        case _, _, ast.Constant(value=held) if held == NEUTRAL[type(made)]:
            return left
        case (ast.Constant(value=0), ast.Add(), _) | (ast.Constant(value=1), ast.Mult(), _):
            return right
        case (
            ast.BinOp(left=inner, op=ast.Add() | ast.Sub() as first, right=ast.Constant(value=int(one))),
            ast.Add() | ast.Sub(),
            ast.Constant(value=int(other)),
        ):
            past = COMPUTED[type(made)](one if isinstance(first, ast.Add) else -one, other)
            return binary(inner, ast.Add() if past >= 0 else ast.Sub(), ast.Constant(abs(past)))
    return ast.BinOp(left, made, right)


def call(function: str | ast.expr, *arguments: ast.expr) -> ast.expr:
    """A call of a function by its name, or of a method."""
    return ast.Call(ast.Name(function, LOAD) if isinstance(function, str) else function, [*arguments], [])


def expression(text: str) -> ast.expr:
    """The expression that `text` spells."""
    return ast.parse(text, mode="eval").body


def integer(node: ast.expr) -> int | None:
    """The value of an integer literal, `-1` too, None for any other expression."""
    try:
        value = ast.literal_eval(node)
    except ValueError:
        return None
    return value if type(value) is int else None


def is_literal(taken: ast.expr) -> bool:
    """Whether a subscript takes integer literals of an axis, as `0`, `:` and `1:-1` are."""
    bounds = [taken.lower, taken.upper, taken.step] if isinstance(taken, ast.Slice) else [taken]
    return all(each is None or integer(each) is not None for each in bounds)


def is_new(taken: ast.expr) -> bool:
    """Whether a subscript adds an axis of extent 1 there, as `None` does."""
    return isinstance(taken, ast.Constant) and taken.value is None


def is_row(place: ast.expr) -> bool:
    """Whether the place on an axis is a row along it, and not one element."""
    return isinstance(place, ast.Slice)


def located[N: ast.AST](node: N, place: ast.AST) -> N:
    """`node`, with each part of it where `place` is in the source."""
    for each in ast.walk(node):
        ast.copy_location(each, place)
    return node


@value
class Window:
    """The elements that a slice takes of an axis: where they start and the step between two.

    held: how many there are, for an axis of any length.
    count: the same, or 1 for a window that holds one element of every long axis, as `x[:1]` and `x[-1:]` do."""

    count: ast.expr
    held: ast.expr
    start: ast.expr
    step: int

    @classmethod
    def of(cls, taken: ast.Slice, extent: ast.expr) -> Window:
        """The window `lower:upper:step` of an axis of `extent`, whose negative bounds count from the end."""
        lower, upper, step = (
            None if each is None else integer(each) for each in (taken.lower, taken.upper, taken.step)
        )
        if not is_literal(taken) or step == 0:
            raise CaptureError(None, REFUSED_VIEW.format(ast.unparse(taken)))
        step, last = step or 1, binary(extent, ast.Sub(), ast.Constant(1))
        if step > 0:
            start = cls._bound(lower or 0, extent, least=0)
            apart = binary(extent if upper is None else cls._bound(upper, extent, most=extent), ast.Sub(), start)
        else:
            start = last if lower is None else cls._bound(lower, extent, most=last)
            past = ast.Constant(1) if upper is None else cls._bound(upper, extent, least=-1)
            apart = binary(start, ast.Add() if upper is None else ast.Sub(), past)
        kept = {len(range(*slice(lower, upper, step).indices(size))) for size in (LONG, LONG + 1)}
        count = binary(binary(apart, ast.Add(), ast.Constant(abs(step) - 1)), ast.FloorDiv(), ast.Constant(abs(step)))
        whole = lower is None and (upper is None or (step > 0 and upper >= 0))
        held = count if whole else call("max", ast.Constant(0), count)
        return cls(count=ast.Constant(1) if kept == {1} else held, held=held, start=start, step=step)

    @staticmethod
    def _bound(place: int, extent: ast.expr, least: int | None = None, most: ast.expr | None = None) -> ast.expr:
        """A bound of a slice as a place: one below 0 counts from the end, and it stays in the axis."""
        if place >= 0:
            return ast.Constant(place) if most is None else call("min", ast.Constant(place), most)
        back = binary(extent, ast.Sub(), ast.Constant(-place))
        return back if least is None else call("max", back, ast.Constant(least))

    def place(self, index: ast.expr) -> ast.expr:
        """Where the element `index` of the window is on the axis."""
        along = binary(index, ast.Mult(), ast.Constant(abs(self.step)))
        ahead = self.step > 0 and isinstance(self.start, ast.Constant)
        return binary(along, ast.Add(), self.start) if ahead else binary(self.start, SIGNS[self.step > 0], along)
