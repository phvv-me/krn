import weakref
from collections.abc import Callable, Hashable, Sequence
from dataclasses import is_dataclass
from typing import TYPE_CHECKING

import numpy as np

from ...compiler.dtypes import Sketch, is_sketch_type
from ...frontend.kernel import Kernel, holds_device_values, numbers_partial, view_key
from ...frontend.memory import Tensor
from .. import operation
from ..forms import Form

if TYPE_CHECKING:
    from _typeshed import DataclassInstance

    from ...backends.staged import Staged
    from ...runtime.api import HostArgument

type Held = weakref.ref[Tensor | DataclassInstance] | tuple[type, str] | Sketch | Kernel | Form | DataclassInstance


class Repeat:
    """An encoded launch and the arguments it was encoded from: each tensor and each struct of device tensors by
    identity, each number by type and text, and each number type, kernel and struct of numbers by equality, which for
    a kernel is its identity."""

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
            if isinstance(argument, Tensor) or holds_device_values(argument)
            else argument
            if is_sketch_type(argument) or isinstance(argument, Kernel | Form) or is_dataclass(argument)
            else (type(argument), repr(argument))
            for argument in arguments
        )

    def operands(self, arguments: tuple[HostArgument, ...]) -> tuple[HostArgument, ...] | None:
        """The values the encoded launch takes from a call's arguments, or None for another call."""
        if len(arguments) != len(self._held) or not all(map(_is_same, self._held, arguments, strict=True)):
            return None
        if not operation.current(self.stamp):
            return None
        return tuple(arguments[position] for position in self.positions)


def _is_same(held: Held, given: HostArgument) -> bool:
    if isinstance(held, weakref.ref):
        return held() is given
    if not isinstance(held, tuple):
        return held == given
    return type(given) is held[0] and repr(given) == held[1]


def layout_key(arguments: Sequence[HostArgument]) -> tuple[Hashable, ...] | None:
    """What an encoded launch depends on in a call's arguments besides each tensor's storage, so that later tensors of
    the same layouts take it encoded again: each tensor's type and view but for its owner, and each other value as
    `Repeat` holds it."""
    storages: set[int] = set()
    key: list[Hashable] = []
    for argument in arguments:
        if isinstance(argument, Tensor):
            if id(argument.allocation) in storages:
                return None
            storages.add(id(argument.allocation))
            key.append(view_key(argument))
        elif isinstance(argument, Kernel | Form):
            key.append((Kernel, id(argument)))
        elif holds_device_values(argument):
            return None
        elif (
            is_sketch_type(argument)
            or is_dataclass(argument)
            or isinstance(argument, bool | int | float | np.generic)
            or numbers_partial(argument)
        ):
            key.append((type(argument), repr(argument)))
        else:
            return None
    return tuple(key)
