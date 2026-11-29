import struct
from abc import ABCMeta, abstractmethod
from collections.abc import Iterator, Mapping
from dataclasses import replace
from fractions import Fraction
from functools import cached_property

import numpy as np

from .._internals.layout import Lowering, ViewDescriptor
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
from .arguments import host_view
from .permission import Permission
from .validate import mismatched_kind, stores_as

FORMATS = {
    U1: "?", U8: "B", uint(16): "H", U32: "I", U64: "Q", sint(8): "b", sint(16): "h", sint(32): "i", sint(64): "q",
    F16: "e", F32: "f", F64: "d", PY_INT: "q", PY_FLOAT: "d", I8X4: "I", U8X4: "I", I16X2: "I", U16X2: "I",
}  # fmt: skip

type Number = int | float
type Value = Number | complex | Fraction | LaunchTensor | Mapping[str, Value]


class LaunchTensor(metaclass=ABCMeta):
    """A device tensor as a launch record reads it. The record carries the view's element strides and offset, so a
    tensor that is not dense passes its own strides. `_view` is the view that addresses its elements, of type
    `_element`."""

    _element: Dtype
    _view: ViewDescriptor

    @property
    def element(self) -> Dtype:
        """The element type, which the kernel parameter must declare."""
        return self._element

    @property
    def permission(self) -> Permission:
        """What the kernel may do with this memory. Memory krn allocates is writable and owned; an import carries the
        record its `from_dlpack` call granted."""
        return Permission()

    @property
    @abstractmethod
    def pointer(self) -> int:
        """The address of the storage that the view's offset counts from."""

    @cached_property
    def record(self) -> bytes:
        """The words a launch passes after the pointer, an int64 each."""
        view = self.view
        return struct.pack(f"<{2 * len(view.shape) + 1}q", *view.shape, *view.element_strides, view.element_offset)

    @property
    def view(self) -> ViewDescriptor:
        """The shape, byte strides and byte offset of the tensor over its storage."""
        return self._view


def device_view(array: np.ndarray) -> ViewDescriptor:
    """The view a device copy of `array` takes: its shape, byte strides and writability over a span that starts at byte
    0, since the upload copies the span from the array's first element. A strided host array keeps its strides."""
    return replace(host_view(array, Lowering.CUDA), byte_offset=0, owner="cuda memory", device="cuda")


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
