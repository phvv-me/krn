"""The launch records the tile backends share: a CUDA stream read through its protocol, and the arguments a tile
kernel's parameters take. A tensor passes as the device array it is, and a number as a numpy scalar of the parameter's
dtype, so the tile compiler types it as the kernel declares."""

from collections.abc import Iterator, Mapping, Sequence

import numpy as np

from krn._internals.cutile.kernel_text import takes_argument
from krn.backends._cuda_python import CudaStream, breakpoint_sites
from krn.compiler.dtypes import Dtype
from krn.compiler.ir import Kernel, ParamType, StructType, TensorType
from krn.errors import TargetError
from krn.facts.targets import Target
from krn.runtime.api import HostArgument, Stream
from krn.runtime.cuda_launch import FORMATS, LaunchTensor
from krn.runtime.validate import mismatched_kind
from krn.types.numbers.scalar import Scalar

type Argument = np.generic | LaunchTensor


def refuse_breakpoints(kernel: Kernel, target: Target, backend: str) -> None:
    """Refuse a kernel with `breakpoint()` on a tile backend, which lowers no device breakpoint: only cuda-python stops
    on the device. Named by the first breakpoint's line, with the way out."""
    if sites := breakpoint_sites(kernel):
        raise TargetError(
            "breakpoint()",
            target.arch,
            f"the {backend} backend lowers no device breakpoint yet, a gap in krn rather than in the hardware",
            'run the kernel with krn.configure(backend="cuda-python") under cuda-gdb',
            span=sites[0],
        )


def cuda_stream(stream: Stream, backend: str) -> CudaStream:
    if not isinstance(stream, CudaStream):
        raise TypeError(f"the {backend} backend launches on a CUDA stream, not {type(stream).__name__}")
    return stream


def launch_arguments(kernel: Kernel, arguments: Sequence[HostArgument], backend: str) -> tuple[Argument, ...]:
    """The launch arguments of the printed function, in its order: a folded struct has none."""
    return tuple(
        argument
        for (name, kind), value in zip(kernel.params, arguments, strict=True)
        if takes_argument(kind)
        for argument in _arguments(name, kind, value, backend)
    )


def _arguments(name: str, kind: ParamType, argument: HostArgument, backend: str) -> Iterator[Argument]:
    """One parameter's arguments: a struct's fields in declaration order, as the cuda-python route's `flatten` lays them
    out, and any other parameter as one argument."""
    match kind, argument:
        case StructType(), Mapping():
            for field, field_kind in kind.fields:
                yield from _arguments(field, field_kind, argument[field], backend)
        case _:
            yield _argument(name, kind, argument, backend)


def _argument(name: str, kind: ParamType, argument: HostArgument, backend: str) -> Argument:
    match kind, argument:
        case TensorType(), LaunchTensor() if argument.element == kind.dtype and len(argument.view.shape) == kind.rank:
            return argument
        case TensorType(), LaunchTensor():
            raise mismatched_kind(name, kind, str(argument.element), argument.view.shape)
        case Dtype(), Scalar():
            return np.dtype(FORMATS[kind]).type(argument.value)
        case Dtype(), int() | float() | np.generic():
            return np.dtype(FORMATS[kind]).type(argument)
    raise TypeError(f"a {backend} launch takes device tensors and numbers, not {type(argument).__name__}")
