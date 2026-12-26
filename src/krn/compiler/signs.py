"""Whether a place is below 0, which counts from the end of its axis."""

from collections.abc import Callable, Collection, Iterable, Iterator, Mapping

from .around import Around
from .dtypes import I32, Kind
from .ir import Binary, Cast, Expr, Fn, Math, Op, Param, Select, Var

FAR = 3_000
KEEPS = (Op.ADD, Op.DIV, Op.MUL, Op.SHL, Op.SHR)


def is_natural(place: Expr, around: Around, is_count: Callable[[Expr], bool]) -> bool:
    """Whether `place` is made only of numbers that are never below 0, in ways that keep it so.

    is_count: whether an expression alone is such a number, as a length or a thread's index."""

    def holds(node: Expr) -> bool:
        if is_count(node) or node.dtype.kind is Kind.UINT:
            return True
        match node:
            case Param(path=path):
                return ".".join(path) in around.above
            case Var(name=name) if name in around.ranges:
                low, _, step = around.ranges[name]
                return step > 0 and holds(low)
            case Var(name=name):
                return any(name == var.name for var, _ in around.items) or (
                    name in around.meanings and holds(around.meanings[name])
                )
            case Cast(operand=operand):
                return (node.dtype.kind is not Kind.SINT or node.dtype.bits >= I32.bits) and holds(operand)
            case Binary(op=op, lhs=lhs, rhs=rhs) if op in KEEPS:
                return holds(lhs) and holds(rhs)
            case Binary(op=Op.MOD, rhs=rhs):
                return holds(rhs)
            case Binary(op=Op.AND, lhs=lhs, rhs=rhs):
                return holds(lhs) or holds(rhs)
            case Select(then=then, orelse=orelse) | Math(fn=Fn.MINIMUM, args=(then, orelse)):
                return holds(then) and holds(orelse)
            case Math(fn=Fn.MAXIMUM, args=args):
                return any(map(holds, args))
        return False

    return holds(place)


def signs(place: Expr, around: Around) -> set[bool]:
    """Whether `place` is below 0 in the passes that reach it: both where it varies or cannot be told.

    Each argument is taken to be anything that a launch may give it, and every length to be alike, unless `place` is
    below 0 in all passes then, as `i - kernel.shape[0]` is."""
    if (symbols := around.symbols(place)) is None:
        return {False, True}
    found = _joined(around.below(place, turned, scale) for turned in _turns(symbols, around.above) for scale in (1, 2))
    if found == {True}:
        found |= _joined(around.below(place, {name: 1}, 1) for name, is_length in symbols.items() if is_length)
    return found or {False, True}


def _joined(tried: Iterable[set[bool]]) -> set[bool]:
    """What the trials find together, none run after both answers are known."""
    found: set[bool] = set()
    for each in tried:
        found |= each
        if len(found) > 1:
            break
    return found


def _turns(symbols: Mapping[str, bool], above: Collection[str]) -> Iterator[dict[str, int]]:
    """The arguments among `symbols` as 1 or 0 each, then each of them in turn as another number."""
    held = {name: int(name in above) for name, is_length in symbols.items() if not is_length}
    yield held
    for name, least in held.items():
        yield from ({**held, name: other} for other in ((FAR,) if least else (1, FAR, -1, -FAR)))
