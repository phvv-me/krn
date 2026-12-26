from collections.abc import Buffer, Hashable, Mapping, Sequence
from typing import Protocol, runtime_checkable

import numpy as np

from .._internals.dlpack_abi import Lease
from ..frontend.memory import SupportsDLPack


@runtime_checkable
class SupportsArray(Protocol):
    """The NumPy array protocol: an object whose `__array__` gives the array it holds."""

    def __array__(self) -> np.ndarray: ...


@runtime_checkable
class SupportsArrayInterface(Protocol):
    """The NumPy array interface: a mapping that names a host pointer, a shape, a typestr and strides."""

    @property
    def __array_interface__(self) -> Mapping[str, Hashable]: ...


type Nested = Sequence[Nested] | int | float | bool
type Source = SupportsDLPack | SupportsArray | SupportsArrayInterface | Buffer | Nested


def host_array(obj: Source, *, typed: bool) -> np.ndarray:
    """The values of a host object as an array, over the object's own memory where a protocol of it describes that.

    typed: whether the caller names the element type. Otherwise a Python float is float32, as torch makes it."""
    if isinstance(obj, SupportsDLPack) and not isinstance(obj, SupportsArrayInterface):
        try:
            return _leased(obj).array()
        except BufferError:
            return np.asarray(obj)
    array = np.asarray(memoryview(obj) if isinstance(obj, bytes) else obj)
    python = isinstance(obj, list | tuple | int | float | bool)
    return array.astype(np.float32) if python and not typed and array.dtype == np.float64 else array


def _leased(producer: SupportsDLPack) -> Lease:
    """The tensor `producer` exports. A producer that predates `max_version` takes the call it understands."""
    try:
        return Lease(producer.__dlpack__(max_version=(1, 4)))
    except TypeError:
        return Lease(producer.__dlpack__())
