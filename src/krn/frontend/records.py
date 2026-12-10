import sys
from dataclasses import dataclass, fields
from types import NoneType, UnionType
from typing import TYPE_CHECKING, Literal, cast, dataclass_transform, get_args, get_origin

from .._internals.annotations import Annotation, evaluated
from ..types.numbers.scalar import Scalar

if TYPE_CHECKING:
    from _typeshed import DataclassInstance

STRUCT_FILE = "__krn_file__"
_DECLARED: dict[str, list[type]] = {}


@dataclass_transform(frozen_default=True)
def struct[C: type](cls: C) -> C:
    """A record passed to kernels by value. One class gives the host encoder and the device type, with methods."""
    setattr(cls, STRUCT_FILE, sys._getframe(1).f_code.co_filename)
    _DECLARED.setdefault(cls.__name__, []).append(cls)
    return cast(C, dataclass(frozen=True)(cls))


def declared_struct(name: str) -> type | None:
    """The one struct class of this name, which a kernel of another module takes as an argument, or None when no
    struct or more than one has the name."""
    classes = _DECLARED.get(name, ())
    return classes[0] if len(classes) == 1 else None


def holds_numbers_only(value: DataclassInstance) -> bool:
    """Whether a struct holds numbers alone, so two equal structs pass the same values to a launch."""
    return all(isinstance(getattr(value, field.name), bool | int | float | Scalar) for field in fields(value))


def folded(annotation: Annotation) -> bool:
    """Whether a struct field of this annotation folds into the kernel at capture: a bool, a mode (`Literal[0, 1, 2]`),
    a number type (`type[F]`) or an optional value (`int | None`). The compiler's `FieldDef.is_const` reads the same
    rule from the source."""
    origin = get_origin(annotation)
    if annotation is bool or origin in (type, Literal):
        return True
    return origin is UnionType and NoneType in get_args(annotation)


def holds_settings(struct: type[DataclassInstance]) -> bool:
    """Whether a struct holds settings only, numbers and number types, so it configures a kernel rather than carrying
    its data."""
    module = sys.modules[struct.__module__]
    return all(
        (annotation := evaluated(field.type, module)) in (int, float) or folded(annotation) for field in fields(struct)
    )


@dataclass(frozen=True, slots=True, eq=False, repr=False)
class Auto:
    """The type of AUTO; choices compare by identity."""

    def __repr__(self) -> str:
        return "AUTO"


AUTO = Auto()
