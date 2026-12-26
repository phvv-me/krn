import numbers
from collections.abc import Hashable, Sequence
from dataclasses import fields, is_dataclass
from functools import partial
from typing import TYPE_CHECKING

import numpy as np

from ...enums import Hold
from ...frontend.kernel import (
    Kernel,
    Keyword,
    hold_of,
    holds_device_values,
    tensors_partial,
    view_key,
)
from ...frontend.memory import Tensor
from ...types.numbers.scalar import Scalar
from ..forms import Form
from .callables import tensors

if TYPE_CHECKING:
    from ...runtime.api import HostArgument

type Place = int | tuple[int, int]


def placed[V: Keyword](values: Sequence[V], places: Sequence[Place]) -> list[V | np.ndarray | Tensor]:
    """The value at each place among a call's values: the value at a position, or the tensor at `(position, n)`, the
    n-th tensor that the partial at that position binds."""
    return [values[place] if isinstance(place, int) else tensors(values[place[0]])[place[1]] for place in places]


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
    """What an encoded launch depends on in a call's arguments besides each tensor's storage: each tensor's type and
    view, which of them share storage, and each other value by type and text.

    None for a call that places a host array, whose launch copies it."""
    key: list[Hashable] = []
    storages: list[int] = []
    for argument in arguments:
        values: Sequence[Keyword] = (argument,)
        if tensors_partial(argument):
            key.append((argument.func, *argument.keywords))
            values = (*argument.args, *argument.keywords.values())
        elif holds_device_values(argument):
            key.append(type(argument))
            values = [getattr(argument, each.name) for each in fields(argument)]
        for value in values:
            if isinstance(value, Tensor):
                storages.append(value._storage_id)
                key.append((view_key(value), storages.index(value._storage_id)))
            elif isinstance(value, Kernel | Form):
                key.append(value)
            elif hold_of(value) is Hold.VALUE:
                key.append((type(value), repr(value)))
            else:
                return None
    return tuple(key)
