"""The arguments of one device launch, staged for the device's memory.

A device backend reads device memory. Each NumPy array is copied in on the launch stream with its strides, and each
array the kernel writes is copied back into the caller's memory once the launch has run, so a call with a NumPy argument
returns with its results in the caller's arrays. A device tensor is passed as it is.
"""

from collections.abc import Mapping
from dataclasses import fields, is_dataclass, replace

import numpy as np

from krn.compiler.dtypes import F4E2M1X2
from krn.compiler.heuristics import Extent
from krn.compiler.ir import Kernel as IrKernel
from krn.compiler.ir import ParamType, TensorType
from krn.errors import TargetError
from krn.frontend.memory import Tensor
from krn.runtime.api import Device, Event, HostArgument
from krn.runtime.arguments import host_extent, tensor_extents
from krn.runtime.cuda_launch import LaunchTensor
from krn.runtime.permission import check_write
from krn.runtime.validate import check_aliases, check_writable

DEVICE_SPACE = 1 << 62  # above every host address; each device storage of a launch takes one range of STORAGE_RANGE
STORAGE_RANGE = 1 << 40


def _packs(declared: ParamType) -> bool:
    """Whether a parameter takes its NumPy argument packed: a float4 parameter declared f4e2m1x2."""
    return isinstance(declared, TensorType) and declared.dtype == F4E2M1X2


class StagedSpaces:
    """Where the arguments of one launch sit in the address space the alias check compares. A host array keeps its
    address. A device tensor's storage takes a range of its own, found by its pointer, so two views conflict only when
    they share a storage and their byte spans meet. Device memory cannot be compared by address, since a backend's
    pointer may be a token or a handle rather than an address."""

    def __init__(self) -> None:
        self._storages: dict[int, int] = {}

    def extent(self, argument: HostArgument, write: bool) -> Extent:
        if isinstance(argument, np.ndarray):
            return host_extent(argument, write)
        if isinstance(argument, LaunchTensor):
            index = self._storages.setdefault(argument.pointer, len(self._storages))
            base = DEVICE_SPACE + index * STORAGE_RANGE
            return Extent(base + argument.view.start, base + argument.view.end, write)
        return Extent(0, 0, write)


class Uploads:
    """The NumPy arguments of one device launch. Each is copied to a device tensor on the launch stream before the
    launch, and each array the kernel writes is copied back into the caller's memory after it has run. Two arguments
    whose bytes overlap, one of them written, are refused before anything is copied."""

    def __init__(self, device: Device, arguments: Mapping[str, HostArgument], kernel: IrKernel) -> None:
        self.device, self.written = device, kernel.written
        self.packed = {(name,) for name, declared in kernel.params if _packs(declared)}
        self.returns: list[tuple[np.ndarray, Tensor]] = []
        if kernel.written:  # two arguments can conflict only when one of them is written
            check_aliases(tensor_extents(kernel, tuple(arguments.values()), StagedSpaces().extent))
        self.arguments = {name: self._in((name,), argument) for name, argument in arguments.items()}

    def settle(self, event: Event) -> Event:
        """Copy each written array back into the caller's memory and return the event of the last copy, or `event` when
        the launch wrote no array. The copies queue behind the launch on its stream."""
        done = event
        for array, tensor in self.returns:
            done = self.device.copy_out(array, tensor)
        return done

    def _in(self, path: tuple[str, ...], argument: HostArgument) -> HostArgument:
        match argument:
            case np.ndarray():
                return self._copy_in(path, argument)
            case LaunchTensor():
                if path in self.written:
                    check_write(".".join(path), argument.permission, self.device.target.arch)
                return argument
            case _ if is_dataclass(argument) and not isinstance(argument, type):
                members = {
                    f.name: self._in((*path, f.name), getattr(argument, f.name)) for f in fields(argument) if f.init
                }
                return replace(argument, **members)
            case _:
                return argument

    def _copy_in(self, path: tuple[str, ...], array: np.ndarray) -> Tensor:
        written = path in self.written
        if written:
            check_writable(".".join(path), array, write=True)
        if self.device.launch_stream().capturing:
            raise TargetError(
                f"a NumPy argument `{'.'.join(path)}` of a graph",
                self.device.target.arch,
                "the copy from host memory waits for the host, which a graph capture cannot record",
                f"copy it to the device first with krn.tensor({'.'.join(path)}, device=device) and pass that tensor",
            )
        tensor = self.device._upload(array, packed=path in self.packed)
        if written:
            self.returns.append((array, tensor))
        return tensor
