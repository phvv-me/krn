"""The digits that a loop over several counts splits the number of a row into, as `i` and `j` of `i * n + j`."""

from collections.abc import Iterable, Mapping
from dataclasses import replace

from ....compiler.ir import Op as Arith
from ...dataclass import node
from ..ops import Binary, Cast, Const, Op
from ..values import Value

type Made = Mapping[Value, Op]
type _Size = tuple[int, tuple[int, ...]]


def _times(one: _Size, other: _Size) -> _Size:
    return one[0] * other[0], tuple(sorted((*one[1], *other[1])))


def _plain(number: Value, made: Made) -> Value:
    """`number` before its casts."""
    while isinstance(op := made.get(number), Cast):
        number = op.x
    return number


def _size(extent: Value, made: Made) -> _Size:
    """`extent` as the product of its known factors, and the sorted ids of the others."""
    extent = _plain(extent, made)
    match made.get(extent):
        case Const(value=int(known)):
            return known, ()
        case Binary(op=Arith.MUL, lhs=lhs, rhs=rhs):
            return _times(_size(lhs, made), _size(rhs, made))
    return 1, (extent.id,)


@node
class Digit:
    """The quotient of `number` by `below`, or the remainder of that quotient by `size` where there is one."""

    number: Value
    below: _Size = (1, ())
    size: _Size | None = None

    @classmethod
    def of(cls, place: Value, made: Made) -> Digit:
        """What `place` is of the number that divisions and remainders take it from."""
        place = _plain(place, made)
        match made.get(place):
            case Binary(op=Arith.DIV | Arith.MOD as cut, lhs=lhs, rhs=rhs):
                whole, size = cls.of(lhs, made), _size(rhs, made)
                if whole.size is None:
                    left = replace(whole, below=_times(whole.below, size))
                    return left if cut is Arith.DIV else replace(whole, size=size)
        return cls(place)


def has_every_digit(places: Iterable[Value], made: Made) -> bool:
    """Whether `places` tell one row from every other, since they hold each digit of its number.

    A place that is no part of a row's number, as one read from a table, counts as a number of its own."""
    digits = [Digit.of(place, made) for place in places if not isinstance(made.get(_plain(place, made)), Const)]
    if len({digit.number for digit in digits}) > 1:
        return True
    reached: _Size = (1, ())
    while (found := next((digit for digit in digits if digit.below == reached), None)) is not None:
        if found.size is None:
            return True
        digits.remove(found)
        reached = _times(reached, found.size)
    return False
