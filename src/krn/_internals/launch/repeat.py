"""A recent launch of a launcher, kept so that a call with the same arguments submits it again."""

import weakref
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

from ...frontend.memory import Tensor
from .. import operation

if TYPE_CHECKING:
    from ...backends.staged import Staged
    from ...runtime.api import HostArgument

type Held = weakref.ref[Tensor] | tuple[type, str]


class Repeat:
    """An encoded launch and the arguments it was encoded from: each tensor by identity, each number by type and text.

    A call that passes the same tensors and numbers has the shapes, views, storage and layouts the first launch was
    checked and encoded with, since a tensor never changes them. Each tensor is held weakly and `forget` is called
    with this launch when one dies, so the memo keeps no memory alive. `positions` are the arguments the compiled
    function takes, in its parameter order, and `stamp` the operation tables the plan was captured under."""

    def __init__(
        self,
        staged: Staged,
        arguments: Sequence[HostArgument],
        positions: tuple[int, ...],
        stamp: operation.Stamp,
        forget: Callable[[Repeat], None],
    ) -> None:
        self.staged, self.positions, self.stamp = staged, positions, stamp
        self._held: tuple[Held, ...] = tuple(
            weakref.ref(argument, lambda _: forget(self))
            if isinstance(argument, Tensor)
            else (type(argument), repr(argument))
            for argument in arguments
        )

    def operands(self, arguments: tuple[HostArgument, ...]) -> tuple[HostArgument, ...] | None:
        """The values the encoded launch takes from a call's arguments, or None for another call.

        A call of other arguments is another call, and so is any call after an operation the plan consulted has
        changed."""
        if len(arguments) != len(self._held) or not all(map(_is_same, self._held, arguments, strict=True)):
            return None
        if not operation.current(self.stamp):
            return None
        return tuple(arguments[position] for position in self.positions)


def _is_same(held: Held, given: HostArgument) -> bool:
    if isinstance(held, weakref.ref):
        return held() is given
    return type(given) is held[0] and repr(given) == held[1]
