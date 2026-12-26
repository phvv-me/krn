import numbers
import weakref
from collections.abc import Callable, Hashable, Sequence
from dataclasses import fields, is_dataclass
from functools import partial
from typing import TYPE_CHECKING

import numpy as np

from ...compiler.dtypes import Sketch, is_sketch_type
from ...enums import Hold
from ...frontend.kernel import (
    Binding,
    Kernel,
    Keyword,
    hold_of,
    holds_device_values,
    sharing,
    tensors_partial,
    view_key,
)
from ...frontend.memory import Tensor
from ...types.numbers.scalar import Scalar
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


def placed[V: Keyword](values: Sequence[V], places: Sequence[Place]) -> list[V | np.ndarray | Tensor]:
    """The value at each place among a call's values: the value at a position, or the tensor at `(position, n)`, the
    n-th tensor that the partial at that position binds."""
    return [values[place] if isinstance(place, int) else tensors(values[place[0]])[place[1]] for place in places]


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
        self._held: tuple[Held, ...] = tuple(map(self._kept, arguments))

    def operands(self, arguments: tuple[HostArgument, ...]) -> tuple[HostArgument, ...] | None:
        """The values the encoded launch takes from a call's arguments, or None for another call."""
        if len(arguments) != len(self._held) or not all(map(_is_same, self._held, arguments, strict=True)):
            return None
        if not operation.current(self.stamp):
            return None
        return tuple(placed(arguments, self.places))

    def _kept(self, argument: HostArgument) -> Held:
        if tensors_partial(argument):
            return Binding(argument, lambda _: self._forget(self))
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
        return matches_kept(held, given)
    return type(given) is held[0] and repr(given) == held[1]


def _matches_partial(held: partial, given: partial) -> bool:
    """Compare positional slots in order and keywords by name."""
    if not (
        (held.func is given.func or matches_kept(held.func, given.func))
        and len(held.args) == len(given.args)
        and len(held.keywords) == len(given.keywords)
        and (not held.args or all(map(matches_kept, held.args, given.args, strict=True)))
    ):
        return False
    for key, value in held.keywords.items():
        if key not in given.keywords or not matches_kept(value, given.keywords[key]):
            return False
    return True


def _matches_value(held: Hashable | HostArgument, given: Hashable | HostArgument) -> bool:
    """Compare scalar bits, typed fields and ordinary values."""
    if isinstance(held, Scalar) and isinstance(given, Scalar):
        return held.dtype == given.dtype and matches_kept(held.value, given.value)
    if isinstance(held, numbers.Real) and isinstance(given, numbers.Real) and not isinstance(held, numbers.Integral):
        return np.float64(float(held)).tobytes() == np.float64(float(given)).tobytes()
    if is_dataclass(held) and not isinstance(held, type):
        return all(matches_kept(getattr(held, f.name), getattr(given, f.name)) for f in fields(held))
    return held == given


def matches_kept(held: Hashable | HostArgument, given: Hashable | HostArgument) -> bool:
    """Match a replay by identity, callback bindings or typed value. Arrays require identity."""
    if held is given:
        return True
    if type(held) is not type(given):
        return False
    if isinstance(held, partial) and isinstance(given, partial):
        return _matches_partial(held, given)
    return not isinstance(held, np.ndarray | Tensor) and _matches_value(held, given)


def layout_key(arguments: Sequence[HostArgument]) -> tuple[Hashable, ...] | None:
    """What an encoded launch depends on in a call's arguments besides each tensor's storage, so that later tensors of
    the same layouts take it encoded again: each tensor's type and view but for its owner, and each other value as
    `Repeat` holds it."""
    owners = sharing(arguments)
    if len(set(owners)) != len(owners):
        return None
    key: list[Hashable] = []
    for argument in arguments:
        if isinstance(argument, Tensor):
            key.append(view_key(argument))
        elif isinstance(argument, Kernel | Form):
            key.append((Kernel, id(argument)))
        elif hold_of(argument) is Hold.VALUE:
            key.append((type(argument), repr(argument)))
        else:
            return None
    return tuple(key)
