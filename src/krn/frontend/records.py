"""Records passed to kernels by value, and compile-time fields."""

import sys
from dataclasses import dataclass, fields
from typing import TYPE_CHECKING, cast, dataclass_transform

from ..types.numbers.scalar import Scalar

if TYPE_CHECKING:
    from _typeshed import DataclassInstance

STRUCT_FILE = "__krn_file__"  # the file a struct was declared in, which capture reads its source from
_DECLARED: dict[str, list[type]] = {}  # every struct class by its name, in the order the classes were declared


@dataclass_transform(frozen_default=True)
def struct[C: type](cls: C) -> C:
    """A record passed to kernels by value. One class gives the host encoder and the device type, with methods.

    Fields typed `Const[X]` are compile-time values: they join the cache key and are not marshalled. The class is a
    frozen dataclass on the host, so `Tiling(rows=32)` works and values are hashable cache keys. The class records the
    file it was declared in, because a class in a notebook cell has no module file for `inspect` to read.
    """
    setattr(cls, STRUCT_FILE, sys._getframe(1).f_code.co_filename)
    _DECLARED.setdefault(cls.__name__, []).append(cls)
    return cast(C, dataclass(frozen=True)(cls))  # the checker cannot see that dataclass returns the class it was given


def declared_struct(name: str) -> type | None:
    """The one struct class of this name, which a kernel of another module takes as an argument, or None when no
    struct or more than one has the name."""
    classes = _DECLARED.get(name, ())
    return classes[0] if len(classes) == 1 else None


def holds_numbers_only(value: DataclassInstance) -> bool:
    """Whether a struct holds numbers alone, so two equal structs pass the same values to a launch."""
    return all(isinstance(getattr(value, field.name), bool | int | float | Scalar) for field in fields(value))


type Const[T] = T


@dataclass(frozen=True, slots=True, eq=False, repr=False)
class Auto:
    """The type of AUTO; choices compare by identity."""

    def __repr__(self) -> str:
        return "AUTO"


AUTO = Auto()  # "let the compiler decide from the target": `pipelined(..., stages=AUTO)`
