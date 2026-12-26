import sys
import threading
from typing import NoReturn, Self

import numpy as np

from ..._devices.allocation import Allocation
from ...errors import TargetError
from ...facts.targets import Intel
from ...frontend.tile import Rank
from ...hw.devices.base import Adapter
from ...profile.enums import SpanKind
from ...runtime.completion import Marker, Waiter
from ...runtime.storage import TensorStorage
from ...types.numbers.scalar import Scalar
from .. import drm
from ..layout import Lowering
from ..runtime import CardDevice, CardStream, CardTensor
from . import level_zero as ze
from . import spirv
from .backend import LevelZeroDevice, LevelZeroStream, Program, backend


class IntelEvent(Marker):
    """A driver event the queue signals once the work appended before it has run."""

    fault = ze.LevelZeroError

    def __init__(self, stream: IntelStream) -> None:
        super().__init__(stream)
        self.arch = stream.device.target.arch
        self.native = stream.device.context.event()
        stream.queue.signal(self.native)

    def _reach(self) -> None:
        self.native.wait()

    def _since(self, earlier: Self) -> NoReturn:
        raise TargetError(
            "elapsed_since on a Level Zero event",
            self.arch,
            "the intel backend's markers carry no clock yet",
            "time the launches with host time around a sync",
        )

    def done(self) -> bool:
        return self._done or self.native.reached()


class IntelStream(CardStream["IntelGPUDevice", IntelEvent], LevelZeroStream):
    """An immediate command list on an Intel GPU's compute engine."""

    def __init__(self, device: IntelGPUDevice, queue: ze.Queue) -> None:
        super().__init__(device, IntelEvent, device.allocated_bytes, device.waiter)
        self.queue = queue

    def _follow(self, event: IntelEvent) -> None:
        self.queue.wait(event.native)

    def copy(self, kind: SpanKind, target: int, origin: int, nbytes: int) -> None:
        self.queue.copy(target, origin, nbytes)


class _Storage(TensorStorage):
    """Memory given back to its context when its last view dies. A launch that reads it holds the tensor until a marker
    after the launch has run, so it is never freed under work that reads it. A process that is exiting gives nothing
    back, since the driver frees every allocation of a context."""

    _finalizing = staticmethod(sys.is_finalizing)

    def __del__(self) -> None:
        if self.address and not self._finalizing():
            self.context.free(self.address)

    def __init__(self, allocation: Allocation, context: ze.Context, nbytes: int) -> None:
        self.context, self.address = context, 0
        super().__init__(allocation, context.device_memory(nbytes))


class IntelTensor[E: Scalar, R: Rank = Rank](CardTensor[E, R, _Storage, "IntelGPUDevice"]):
    """Memory of an Intel GPU."""


class IntelGPUDevice(CardDevice[IntelStream, IntelTensor], LevelZeroDevice):
    """One Intel GPU of a Level Zero driver: its context, its queues and the kernels of its programs."""

    default_backend = backend
    lowering = Lowering.CPU
    memory = "level_zero"
    tensor = IntelTensor

    @property
    def toolchain(self) -> str:
        return f"{spirv.version()} to SPIR-V, Level Zero driver {self.gpu.driver_version}"

    def __init__(self, adapter: Adapter, alias: int, generation: int) -> None:
        if not isinstance(adapter.target, Intel) or (ordinal := adapter.ordinal) is None:
            raise TypeError(
                f"{adapter.name} is not an Intel GPU with a Level Zero ordinal, so Level Zero cannot open it"
            )
        super().__init__(adapter, alias, generation)
        self.gpu = ze.loader().gpus[ordinal]
        self.context = self.gpu.context
        self.name = self.gpu.properties.name.decode()
        self._kernels: dict[str, ze.Kernel] = {}
        self._kernels_lock = threading.Lock()
        self.waiter = Waiter(f"krn-level-zero-waiter-{ordinal}")
        self._default_stream = self._open()

    def _fill(self, tensor: IntelTensor, image: np.ndarray) -> None:
        """Wait for the copy, since the driver reads the host array when the copy runs."""
        super()._fill(tensor, image)
        self.launch_stream().sync()

    def _hold(self, nbytes: int, allocation: Allocation) -> _Storage:
        self._allocated += nbytes
        return _Storage(allocation, self.context, nbytes)

    def _open(self) -> IntelStream:
        return IntelStream(self, self.context.queue())

    def load(self, program: Program) -> ze.Kernel:
        with self._kernels_lock:
            if (kernel := self._kernels.get(program.key)) is None:
                module = self.context.module(program.spirv, program.flags)
                kernel = self._kernels[program.key] = module.kernel(program.name)
            return kernel

    def release_idle(self) -> None:
        """krn keeps no idle buffers here. The driver keeps freed memory some seconds for reuse, and offers no way to
        empty that."""

    def resident_bytes(self) -> int:
        """The card's memory this process holds, as the kernel driver counts it."""
        return drm.resident_bytes(self.gpu.pci_bus_id)


DEVICE = IntelGPUDevice
