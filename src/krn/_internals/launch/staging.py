from collections.abc import Mapping
from dataclasses import fields, is_dataclass, replace

import numpy as np

from ...compiler.dtypes import F4E2M1X2, to_sketch
from ...compiler.ir import Kernel as IrKernel
from ...compiler.ir import TensorType
from ...errors import TargetError
from ...frontend.memory import Tensor
from ...runtime.api import Device, Event, HostArgument
from ...runtime.arguments import card_dtype, host_bounds, tensor_extents
from ...runtime.launch_arguments import LaunchTensor
from ...runtime.permission import check_write
from ...runtime.validate import check_aliases, check_writable

DEVICE_SPACE = 1 << 62
STORAGE_RANGE = 1 << 40


class Uploads:
    """The NumPy arguments of one device launch. A device that shares host memory reads each in place; elsewhere, or
    for an array it cannot share, each is copied to a device tensor on the launch stream before the launch, and each
    array the kernel writes is copied back into the caller's memory after it has run."""

    def __init__(self, device: Device, arguments: Mapping[str, HostArgument], kernel: IrKernel) -> None:
        self.device, self.written = device, kernel.written
        self.packed = {
            (name,) for name, kind in kernel.params if isinstance(kind, TensorType) and kind.dtype == F4E2M1X2
        }
        self.returns: list[tuple[np.ndarray, Tensor]] = []
        self._storages: dict[int, int] = {}
        if kernel.written:
            check_aliases(tensor_extents(kernel, tuple(arguments.values()), self._bounds))
        self.arguments = {name: self._in((name,), argument) for name, argument in arguments.items()}

    def _bounds(self, argument: HostArgument) -> tuple[int, int]:
        """Where `argument` sits in the address space the alias check compares.

        A host array sits at its own address, and each device storage in a range of its own."""
        if isinstance(argument, np.ndarray):
            return host_bounds(argument)
        if isinstance(argument, LaunchTensor):
            index = self._storages.setdefault(argument.pointer, len(self._storages))
            base = DEVICE_SPACE + index * STORAGE_RANGE
            return base + argument.view.start, base + argument.view.end
        return 0, 0

    def _copy_in(self, path: tuple[str, ...], array: np.ndarray) -> Tensor:
        written = path in self.written
        if written:
            check_writable(".".join(path), array, write=True)
        self._refuse_capture(path)
        if (shared := self._shared(path, array, write=written)) is not None:
            return shared
        tensor = self.device._upload(array, packed=path in self.packed)
        if written:
            self.returns.append((array, tensor))
        return tensor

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

    def _refuse_capture(self, path: tuple[str, ...]) -> None:
        """Refuse a NumPy argument in a graph capture.

        Its copy waits for the host, which a capture cannot record."""
        if self.device.launch_stream().capturing:
            raise TargetError(
                f"a NumPy argument `{'.'.join(path)}` of a graph",
                self.device.target.arch,
                "the copy from host memory waits for the host, which a graph capture cannot record",
                f"copy it to the device first with krn.tensor({'.'.join(path)}, device=device) and pass that tensor",
            )

    def _shared(self, path: tuple[str, ...], array: np.ndarray, *, write: bool) -> Tensor | None:
        """The view of `array` a device that shares host memory reads in place, or None to copy it.

        A packed array is always copied, since its parameter reads it two elements to a byte."""
        if path in self.packed:
            return None
        return self.device.share(array, to_sketch(card_dtype(array.dtype, self.device.target.arch)), write=write)

    def settle(self, event: Event) -> Event:
        """Copy each written array back into the caller's memory and return the last copy's event.

        That is `event` itself when the launch wrote no array. The copies queue behind the launch on its stream."""
        done = event
        for array, tensor in self.returns:
            done = self.device.copy_out(array, tensor)
        return done
