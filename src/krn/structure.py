"""Storage declarations and dispatch decisions. No tensor contents or addresses."""

import hashlib
import json
from dataclasses import fields
from math import prod
from typing import TYPE_CHECKING

from ._internals.dataclass import node

if TYPE_CHECKING:
    from _typeshed import DataclassInstance

    from .frontend.tensor import Tensor


@node
class Buffer:
    name: str
    dtype: str
    shape: tuple[int, ...]
    nbytes: int
    strides: tuple[int, ...]


@node
class Structure:
    """Logical dimensions and the physical buffers needed to read them."""

    layout: str
    shape: tuple[int, ...]
    buffers: tuple[Buffer, ...]
    parameters: tuple[tuple[str, int], ...] = ()

    @property
    def nbytes(self) -> int:
        return sum(buffer.nbytes for buffer in self.buffers)


@node
class Constraint:
    """One measured or declared value and its inclusive scheduling bounds."""

    name: str
    actual: int
    minimum: int | None = None
    maximum: int | None = None

    @property
    def passed(self) -> bool:
        return (self.minimum is None or self.minimum <= self.actual) and (
            self.maximum is None or self.actual <= self.maximum
        )

    def parameters(self) -> tuple[tuple[str, int], ...]:
        """Keep existing schedule IDs and diffs readable without a second serialization format."""
        return tuple(
            (f"{key}.{self.name}", value)
            for key, value in (("check", self.actual), ("minimum", self.minimum), ("maximum", self.maximum))
            if value is not None
        )


def _members(record: Decision | Structure | Buffer) -> dict:
    """Let JSON walk immutable sequences directly without a recursive asdict copy."""
    return {field.name: getattr(record, field.name) for field in fields(record)}


@node
class Decision:
    """A selection with the eligible routes in priority order and excluded routes by reason."""

    operands: tuple[Structure, ...]
    target: str
    mode: str
    operation: str
    algorithm: str
    output_dtype: str
    order: tuple[str, ...]
    refused: tuple[tuple[str, str], ...]
    policy: str
    implementation: str
    bodies: tuple[str, ...] = ()
    parameters: tuple[tuple[str, str | int], ...] = ()

    @property
    def schedule_id(self) -> str:
        """Identify these dispatch facts across processes, independent of invocation and timing."""
        data = json.dumps(self, default=_members, sort_keys=True, separators=(",", ":")).encode()
        return "krn-v1-" + hashlib.sha256(data).hexdigest()


def _parameters(x: DataclassInstance) -> tuple[tuple[str, int], ...]:
    describe = getattr(x, "storage_parameters", None)
    return () if describe is None else tuple(describe().items())


def _buffer(name: str, x: Tensor) -> Buffer:
    from .compiler.dtypes import from_sketch
    from .types.numbers.floating import name_of

    return Buffer(name, name_of(x.dtype), x.shape, (prod(x.shape) * from_sketch(x.dtype).bits + 7) // 8, x.strides)


def structure(x: Tensor | DataclassInstance) -> Structure:
    """Inspect a declaration without reading or converting its data."""
    from .frontend.records import STORAGE_AXES
    from .frontend.tensor import Tensor

    if isinstance(x, Tensor):
        return Structure("dense", x.shape, (_buffer("values", x),))
    buffers = tuple(
        _buffer(field.name, value) for field in fields(x) if isinstance(value := getattr(x, field.name), Tensor)
    )
    if not (axes := getattr(type(x), STORAGE_AXES, ())):
        raise TypeError(f"{type(x).__name__} declares no tensor storage")
    return Structure(type(x).__name__, tuple(int(getattr(x, axis)) for axis in axes), buffers, _parameters(x))
