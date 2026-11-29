import weakref
from collections.abc import Callable, Hashable, Sequence
from dataclasses import is_dataclass
from functools import partial
from typing import TYPE_CHECKING

import numpy as np

from ...compiler.dtypes import Sketch, is_sketch_type
from ...frontend.kernel import Kernel, holds_device_values, numbers_partial, tensors_partial, view_key
from ...frontend.memory import Tensor
from .. import operation
from ..forms import Form
from .callables import tensors

if TYPE_CHECKING:
    from _typeshed import DataclassInstance

    from ...backends.staged import Staged
    from ...runtime.api import HostArgument

type Kept = weakref.ref[Tensor | DataclassInstance] | tuple[type, str] | Sketch | Kernel | Form | DataclassInstance
type Held = Kept | Binding
type Place = int | tuple[int, int]


class Binding:
    """A partial of a kernel as a launch holds it: the kernel by identity, the keyword names, and each value the
    partial binds as `Repeat` holds an argument, so another partial of the same kernel over the same tensors and
    numbers is the same call."""

    __slots__ = ("kernel", "names", "values")

    def __init__(self, bound: partial, kept: Callable[[HostArgument], Kept]) -> None:
        self.kernel, self.names = bound.func, tuple(bound.keywords)
        self.values = tuple(map(kept, (*bound.args, *bound.keywords.values())))

    def binds(self, given: HostArgument) -> bool:
        if not isinstance(given, partial) or given.func is not self.kernel or tuple(given.keywords) != self.names:
            return False
        values = (*given.args, *given.keywords.values())
        return len(values) == len(self.values) and all(map(_is_same, self.values, values, strict=True))


class Repeat:
    """An encoded launch and the arguments it was encoded from: each tensor and each struct of device tensors by
    identity, each number by type and text, each number type, kernel and struct of numbers by equality, which for a
    kernel is its identity, and a partial that binds device tensors by its kernel and what it binds. `places` names
    where a call holds each value the launch takes: an argument's position, or that of a partial with the place of the
    tensor among those it binds."""

    def __init__(
        self,
        staged: Staged,
        arguments: Sequence[HostArgument],
        places: tuple[Place, ...],
        stamp: operation.Stamp,
        forget: Callable[[Repeat], None],
    ) -> None:
        self.staged, self.places, self.stamp = staged, places, stamp
        self._forget = forget
        self._held: tuple[Held, ...] = tuple(
            Binding(argument, self._kept) if tensors_partial(argument) else self._kept(argument)
            for argument in arguments
        )

    def operands(self, arguments: tuple[HostArgument, ...]) -> tuple[HostArgument, ...] | None:
        """The values the encoded launch takes from a call's arguments, or None for another call."""
        if len(arguments) != len(self._held) or not all(map(_is_same, self._held, arguments, strict=True)):
            return None
        if not operation.current(self.stamp):
            return None
        return self.values(arguments)

    def positions(self) -> tuple[int, ...] | None:
        """The places when each is an argument's position, None when a partial binds one of the values."""
        places = tuple(place for place in self.places if isinstance(place, int))
        return places if len(places) == len(self.places) else None

    def values(self, arguments: tuple[HostArgument, ...]) -> tuple[HostArgument, ...]:
        """The values at this launch's places in a call's arguments."""
        return tuple(
            arguments[place] if isinstance(place, int) else tensors(arguments[place[0]])[place[1]]
            for place in self.places
        )

    def _kept(self, argument: HostArgument) -> Kept:
        if isinstance(argument, Tensor) or holds_device_values(argument):
            return weakref.ref(argument, lambda _: self._forget(self))
        if is_sketch_type(argument) or isinstance(argument, Kernel | Form) or is_dataclass(argument):
            return argument
        return type(argument), repr(argument)


def _is_same(held: Held, given: HostArgument) -> bool:
    if isinstance(held, weakref.ref):
        return held() is given
    if isinstance(held, Binding):
        return held.binds(given)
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
