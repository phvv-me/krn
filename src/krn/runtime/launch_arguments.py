import struct
from collections.abc import Iterator, Mapping
from dataclasses import fields, is_dataclass
from fractions import Fraction
from functools import cached_property
from typing import TYPE_CHECKING

import numpy as np

from .._internals.layout import ViewDescriptor
from ..compiler.dtypes import (
    F16,
    F32,
    F64,
    I8X4,
    I16X2,
    PY_FLOAT,
    PY_INT,
    U1,
    U8,
    U8X4,
    U16X2,
    U32,
    U64,
    Dtype,
    sint,
    uint,
)
from ..compiler.ir import ParamType, StructType, TensorType
from ..errors import PlacementError
from ..types.numbers.scalar import Scalar
from .arguments import struct_fields
from .permission import Permission
from .storage import TensorStorage
from .validate import mismatched_kind, stores_as

if TYPE_CHECKING:
    from .api import HostArgument, Stream

FORMATS = {
    U1: "?",
    U8: "B",
    uint(16): "H",
    U32: "I",
    U64: "Q",
    sint(8): "b",
    sint(16): "h",
    sint(32): "i",
    sint(64): "q",
    F16: "e",
    F32: "f",
    F64: "d",
    PY_INT: "q",
    PY_FLOAT: "d",
    I8X4: "I",
    U8X4: "I",
    I16X2: "I",
    U16X2: "I",
}

type Number = int | float
type Value = Number | complex | Fraction | LaunchTensor | Mapping[str, Value]


class LaunchTensor[S: TensorStorage = TensorStorage]:
    """A device tensor as a launch record reads it. The record carries the view's element strides and offset, so a
    tensor that is not dense passes its own strides. `_view` is the view that addresses its elements, of type
    `_element`, over the memory of `_storage`, which every view of it shares."""

    _element: Dtype
    _storage: S
    _view: ViewDescriptor

    @cached_property
    def record(self) -> bytes:
        """The words a launch passes after the pointer, an int64 each."""
        view = self.view
        return struct.pack(f"<{2 * len(view.shape) + 1}q", *view.shape, *view.element_strides, view.element_offset)

    @property
    def element(self) -> Dtype:
        """The element type, which the kernel parameter must declare."""
        return self._element

    @property
    def permission(self) -> Permission:
        """What the kernel may do with this memory. Memory krn allocates is writable and owned; an import carries the
        record its `from_dlpack` call granted."""
        return self._storage.permission

    @property
    def pointer(self) -> int:
        """The address of the storage that the view's offset counts from."""
        return self._storage.address

    @property
    def producer(self) -> Stream | None:
        """The stream whose queued work last wrote this storage."""
        return self._storage.producer

    @producer.setter
    def producer(self, stream: Stream | None) -> None:
        self._storage.producer = stream

    @property
    def view(self) -> ViewDescriptor:
        """The shape, byte strides and byte offset of the tensor over its storage."""
        return self._view


def tensors_of[A](argument: A) -> Iterator[LaunchTensor]:
    """The device tensors an argument passes. A struct passes those of its fields, a mapping of its values."""
    match argument:
        case LaunchTensor():
            yield argument
        case Mapping():
            yield from (tensor for value in argument.values() for tensor in tensors_of(value))
        case _ if is_dataclass(argument) and not isinstance(argument, type):
            yield from (tensor for field in fields(argument) for tensor in tensors_of(getattr(argument, field.name)))


def value_of(argument: HostArgument, name: str) -> Value:
    """What the argument of parameter `name` passes.

    A number or a device tensor goes as it is, and a struct, or the mapping a library's configuration is, as its fields
    by name."""
    match argument:
        case np.generic():
            return argument.item()
        case Scalar():
            return argument.value
        case LaunchTensor() | int() | float() | complex() | Fraction():
            return argument
        case np.ndarray():
            raise PlacementError(
                f"parameter `{name}` got a NumPy array, which is host memory the device does not read",
                "copy it to the device with krn.tensor(x, device=device) and pass the tensor it returns",
            )
        case Mapping():
            return {field: value_of(part, f"{name}.{field}") for field, part in argument.items()}
        case _ if is_dataclass(argument) and not isinstance(argument, type):
            return {
                field: value_of(getattr(argument, field), f"{name}.{field}")
                for field, folded in struct_fields(type(argument))
                if not folded
            }
    raise TypeError(
        f"parameter `{name}` takes a device tensor, a number or a struct, and its argument is a "
        f"{type(argument).__name__}"
    )


def flatten(name: str, kind: ParamType, value: Value, on: int = 1) -> Iterator[Number]:
    """The parameter values of one argument in order: the number, a tensor's pointer, shape, element strides and element
    offset, or a struct's fields. A pointer is passed on a multiple of `on` bytes: one that is not is moved down to
    one, and the elements it moved by go to the offset, so the kernel reads the same elements."""
    match kind, value:
        case Dtype(is_complex=True), int() | float() | complex():
            yield from (complex(value).real, complex(value).imag)
        case Dtype(is_rational=True), int() | Fraction():
            num, den = Fraction(value).as_integer_ratio()
            yield from (num, den - (den >> (kind.bits // 2 - 1) << kind.bits // 2))
        case Dtype(), int() | float():
            yield value
        case TensorType(), LaunchTensor():
            view = value.view
            if not stores_as(kind.dtype, value.element) or len(view.shape) != kind.rank:
                raise mismatched_kind(name, kind, str(value.element), view.shape)
            past = value.pointer % on
            yield value.pointer - past
            yield from view.shape
            yield from view.element_strides
            yield view.element_offset + past // view.itemsize
        case StructType(fields=()), _:
            return
        case StructType(), Mapping():
            for field, field_kind in kind.fields:
                yield from flatten(field, field_kind, value[field], on)
        case _:
            raise TypeError(f"argument `{name}` is {value!r}, expected {kind}")
