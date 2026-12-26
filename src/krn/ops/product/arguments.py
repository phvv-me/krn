import warnings
from typing import TypeGuard

from ...errors import PerformanceWarning
from ...facts.targets import Apple, Target
from ...frontend.memory import Matrix, Tensor
from ...runtime.api import Device, Stream, place
from ...tracing import PACKAGE
from ...types.numbers.floating import FloatingPoint, f16, name_of
from ..candidates import EIGHT, NARROW
from . import kernels


def call_place(*arguments: Tensor | None) -> tuple[Device, Stream]:
    """The device a library call runs on, the one its tensors live on, and the stream it queues on, which that device
    owns. Tensors on several devices are refused by name."""
    device = place(tuple(argument for argument in arguments if argument is not None))
    return device, device.launch_stream()


def operand(x: Matrix, device: Device) -> Matrix:
    """`x` as a product reads it: widened into a new f16 matrix on the device where `widened` says so."""
    if not widened(x.dtype, device.target):
        return x
    rows, columns = x.shape
    warnings.warn(
        f"matmul widens {rows * columns} {name_of(x.dtype)} elements into a new f16 matrix of {2 * rows * columns} "
        f"bytes: no library and no matrix unit on {device.target.arch} multiplies one as it is stored",
        PerformanceWarning,
        skip_file_prefixes=(PACKAGE,),
    )
    wide = device._empty(f16, rows, columns)
    with device:
        kernels.widened(x, wide)
    return wide


def plane(x: Tensor) -> TypeGuard[Matrix]:
    """Whether a tensor is one matrix; with more axes it is a stack of them."""
    return len(x.shape) == 2


def widened(dtype: type[FloatingPoint], target: Target) -> bool:
    """Whether a product on `target` reads an operand of `dtype` after widening it.

    No library and no matrix unit multiplies an element of fewer than 8 bits, nor of 8 bits on an Apple GPU, and each
    value of one is exact in f16."""
    return dtype in NARROW or (isinstance(target, Apple) and dtype in EIGHT)
