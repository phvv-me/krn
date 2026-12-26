import ctypes
import struct
from collections.abc import Callable, Sequence
from functools import lru_cache
from typing import TYPE_CHECKING

from ..compiler.ir import ParamType, Slot, slots
from ..constants import SPECIALIZATIONS
from ..errors import TargetError
from ..facts.targets import NV
from ..runtime.launch_arguments import FORMATS, LaunchTensor, Number, flatten, value_of

if TYPE_CHECKING:
    from ..compiler.dtypes import Dtype
    from ..runtime.api import HostArgument

type Argument = (
    ctypes.c_bool
    | ctypes.c_int8
    | ctypes.c_uint8
    | ctypes.c_int16
    | ctypes.c_uint16
    | ctypes.c_int32
    | ctypes.c_uint32
    | ctypes.c_int64
    | ctypes.c_uint64
    | ctypes.c_float
    | ctypes.c_double
)

ALIGNMENT = NV.tensor_alignment
CTYPES: dict[str, Callable[..., Argument]] = {
    "?": ctypes.c_bool,
    "b": ctypes.c_int8,
    "B": ctypes.c_uint8,
    "h": ctypes.c_int16,
    "H": ctypes.c_uint16,
    "i": ctypes.c_int32,
    "I": ctypes.c_uint32,
    "q": ctypes.c_int64,
    "Q": ctypes.c_uint64,
    "f": ctypes.c_float,
    "d": ctypes.c_double,
}


@lru_cache(maxsize=SPECIALIZATIONS)
def _slots(name: str, kind: ParamType) -> tuple[Slot, ...]:
    """The C fields of one parameter. A compiled kernel's ABI is fixed, so each launch reads the same fields."""
    return tuple(slots(name, kind))


def c_arguments(abi: Sequence[tuple[str, ParamType]], arguments: Sequence[HostArgument]) -> tuple[Argument, ...]:
    """Return the C values of one launch in the ABI's order.

    Each parameter's fields come as `flatten` yields them, as ctypes, with each tensor pointer on ALIGNMENT bytes,
    which a kernel's vector accesses count on."""
    return tuple(
        _c_value(slot, number)
        for (name, kind), argument in zip(abi, arguments, strict=True)
        for slot, number in zip(
            _slots(name, kind), flatten(name, kind, value_of(argument, name), ALIGNMENT), strict=True
        )
    )


def placed(arguments: Sequence[HostArgument]) -> bool:
    """Tell whether the storage of every tensor argument starts on ALIGNMENT bytes.

    Memory krn allocates does and imported memory may not. A launch then passes each pointer and offset as the tensor
    holds them, so a tensor of the same view takes the launch with its pointer alone replaced."""
    return not any(isinstance(argument, LaunchTensor) and argument.pointer % ALIGNMENT for argument in arguments)


def _c_value(slot: Slot, number: Number) -> Argument:
    """One field as the kernel reads it: a pointer, a 64-bit extent, stride or offset, or the scalar in its own type."""
    match slot.role:
        case "ptr":
            return ctypes.c_uint64(int(number))
        case "scalar":
            return _c_scalar(slot.dtype, number)
    return ctypes.c_int64(int(number))


def _c_scalar(dtype: Dtype, number: Number) -> Argument:
    """One scalar in its C type. ctypes wraps an integer that does not fit, so the range is checked here, and a type
    with no launch format is refused by name."""
    if (fmt := FORMATS.get(dtype)) is None:
        raise TargetError(
            f"a {dtype} scalar argument",
            "a GPU launch",
            f"the launch has no C format for {dtype}",
            "pass a scalar of a type with a launch format, such as f32 or i64, and convert it inside the kernel",
        )
    if dtype.is_int and not dtype.fits(number):
        raise OverflowError(f"{number} does not fit {dtype}, the type of its parameter: pass a value in its range")
    if fmt == "e":
        return ctypes.c_uint16(struct.unpack("<H", struct.pack("<e", number))[0])
    return CTYPES[fmt](number)
