import sys
from collections.abc import Callable
from dataclasses import dataclass, fields, is_dataclass
from types import NoneType, UnionType
from typing import TYPE_CHECKING, Literal, cast, dataclass_transform, get_args, get_origin

from .._internals.annotations import Annotation, evaluated

if TYPE_CHECKING:
    from _typeshed import DataclassInstance

STORAGE_TAG = "__krn_storage_tag__"
STORAGE_AXES = "__krn_axes__"
STRUCT_FILE = "__krn_file__"
_DECLARED: dict[str, list[type]] = {}


@dataclass_transform(frozen_default=True)
def struct[C: type](cls: C) -> C:
    """A record passed to kernels by value. One class gives the host encoder and the device type, with methods."""
    setattr(cls, STRUCT_FILE, sys._getframe(1).f_code.co_filename)
    _DECLARED.setdefault(cls.__name__, []).append(cls)
    return cast(C, dataclass(frozen=True)(cls))


def storage[C: type](*axes: str, tag: str | None = None) -> Callable[[C], C]:
    """Declare a struct with a values buffer and scalar fields for logical extents."""

    def declare(cls: C) -> C:
        if not is_dataclass(cls):
            raise TypeError("apply @storage above @struct")
        names = {f.name for f in fields(cls)}
        if not axes or "values" in axes or len(set(axes)) != len(axes) or not {"values", *axes} <= names:
            raise TypeError("storage needs values and distinct named extents")
        if tag is not None:
            if tag not in names or tag in axes or tag == "values":
                raise TypeError("storage tag must name a separate type field")
            setattr(cls, STORAGE_TAG, tag)
        setattr(cls, STORAGE_AXES, axes)
        return cls

    return declare


def storage_tag(name: str) -> str | None:
    """A type field distinguishing encodings that share a buffer schema."""
    return getattr(declared_struct(name), STORAGE_TAG, None)


def storage_axes(name: str) -> tuple[str, ...]:
    """The declared extents, inherited by layouts sharing a storage interface."""
    return getattr(declared_struct(name), STORAGE_AXES, ())


def declared_struct(name: str) -> type | None:
    """The one struct class of this name, which a kernel of another module takes as an argument, or None when no
    struct or more than one has the name."""
    classes = _DECLARED.get(name, ())
    return classes[0] if len(classes) == 1 else None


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
