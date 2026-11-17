"""Launch checks shared by every backend: what a tensor argument may be for the kernel that receives it. Each backend
compares its own element type and rank, since it owns the mapping from krn dtypes to its host arrays; the refusal is
worded here once."""

from collections.abc import Mapping, Sequence
from dataclasses import fields, is_dataclass
from itertools import combinations
from typing import TYPE_CHECKING

import numpy as np

from krn.compiler.dtypes import F4E2M1, F4E2M1X2, U32, Dtype, Kind
from krn.compiler.heuristics import Extent
from krn.errors import TargetError
from krn.frontend.memory import Tensor

if TYPE_CHECKING:
    from krn.compiler.ir import TensorType
    from krn.runtime.api import HostArgument


def stores_as(declared: Dtype, element: Dtype, host: bool = False) -> bool:
    """Whether an array of `element` holds a parameter declared as `declared`: the same type, for a packed word the
    32-bit unsigned word every backend stores it as, and for a packed float4 parameter a host float4 array, which the
    launch packs. A device tensor of float4 holds one code a byte, so it is not packed. The rank is the caller's
    check."""
    return (
        element == declared
        or (declared.kind is Kind.PACKED and element == U32)
        or (host and declared == F4E2M1X2 and element == F4E2M1)
    )


def mismatched_kind(name: str, expected: TensorType, got: str, shape: tuple[int, ...]) -> TypeError:
    """The refusal of an argument whose element type or rank is not the parameter's. `got` names the element type as
    the backend holds it."""
    return TypeError(f"`{name}` must be a {expected.dtype} array of rank {expected.rank}, got {got} {shape}")


def refuse_host_fields(path: str, argument: HostArgument, target: str) -> None:
    """Refuse a NumPy array in a struct field, at any depth: a struct's fields are device tensors, and only a top-level
    NumPy argument is copied to the device for a launch. `path` names the argument and `target` the device."""
    if not (is_dataclass(argument) and not isinstance(argument, type)):
        return
    for field in fields(argument):
        where, value = f"{path}.{field.name}", getattr(argument, field.name)
        if isinstance(value, np.ndarray):
            raise TargetError(
                f"a NumPy array in the struct field `{where}`",
                target,
                "a struct's fields are device tensors, and only a top-level NumPy argument is copied to the device",
                f"wrap the array with krn.tensor(...), as `{type(argument).__name__}({field.name}=krn.tensor(array), "
                "...)`, and read a result back with its numpy()",
            )
        refuse_host_fields(where, value, target)


def check_writable(name: str, array: np.ndarray, *, write: bool) -> None:
    """Refuse a read-only array that the kernel stores to, since the store would have no storage to land in."""
    if write and not array.flags.writeable:
        raise TypeError(f"`{name}` is read-only but the kernel stores to it: pass a writable array")


def check_extents(
    kernel: str, declared: Mapping[str, tuple[int | None, ...]], arguments: Mapping[str, HostArgument]
) -> None:
    """Refuse an array whose extent differs from a literal dimension its annotation declares, so `Matrix[f16, 4, 8]`
    takes 4 rows and 8 columns. The launch checks it on the host, before any device work; `None` takes any extent."""
    for name, dims in declared.items():
        array = arguments.get(name)
        if not isinstance(array, np.ndarray | Tensor) or len(array.shape) != len(dims):
            continue  # a rank that differs is refused by the backend that launches it
        for axis, (want, extent) in enumerate(zip(dims, array.shape, strict=True)):
            if want is not None and want != extent:
                raise TypeError(
                    f"{kernel}(): `{name}` must have extent {want} on axis {axis}, as its annotation declares, "
                    f"but its shape is {tuple(array.shape)}"
                )


def check_aliases(extents: Sequence[tuple[str, Extent]]) -> None:
    """Refuse two arguments whose bytes overlap when one of them is written. Within one launch a thread may read what
    another has stored, in an order the launch does not define, so the result would depend on the schedule."""
    for (left, first), (right, second) in combinations(extents, 2):
        if first.conflicts(second):
            written, other = (left, right) if first.write else (right, left)
            raise TypeError(
                f"`{written}` overlaps `{other}`: pass the array once and read and write it through one parameter"
            )
