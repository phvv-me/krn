"""Copy a value's tensors to a device.

The column and string helpers allocate their arrays on the default device, and a launch needs every argument on the
device it runs. `placed` copies each tensor of a value, through the host, to `device`, and passes other fields through.
"""

from dataclasses import fields, is_dataclass, replace
from typing import overload

import krn
from krn import Tensor
from krn.frontend.tile import Rank
from krn.runtime.api import Device
from krn.types.numbers.scalar import Scalar


@overload
def placed[E: Scalar, R: Rank](device: Device, value: Tensor[E, R]) -> Tensor[E, R]: ...
@overload
def placed[T](device: Device, value: T) -> T: ...
def placed[T](device: Device, value: Tensor | T) -> Tensor | T:
    """`value` with every tensor in it, through its dataclass fields, copied to `device`."""
    if isinstance(value, Tensor):
        return krn.tensor(value.numpy(), device=device)
    if is_dataclass(value) and not isinstance(value, type):
        return replace(value, **{field.name: placed(device, getattr(value, field.name)) for field in fields(value)})
    return value
