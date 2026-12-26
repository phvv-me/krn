import ctypes
import sys
import threading
from collections.abc import Callable
from functools import cached_property, partial

import numpy as np

from ...facts.targets import Intel
from ...frontend.tile import Rank
from ...hw.devices.base import Adapter
from ...runtime.completion import Marker, Waiter
from ...runtime.storage import TensorStorage
from ...types.numbers.scalar import Scalar
from .. import drm
from ..announce import COMPILES, Clocked, announced, quickest
from ..runtime import CardDevice, CardStream, CardTensor, CopyKind
from . import level_zero as ze
from . import spirv
from .backend import LevelZeroDevice, LevelZeroStream, Program, backend

TICKS = 4096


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

    def done(self) -> bool:
        return self._done or self.native.reached()


class Clock:
    """A GPU's clock against the host's. A B70's ran 98 us a second apart from it (2026-12-26), so both are read before
    the work and again after it, and a time between the two readings is in proportion."""

    def __init__(self, gpu: ze.GPU) -> None:
        self.gpu, self.wrap = gpu, (1 << gpu.properties.timestampValidBits) - 1
        self.origin, self.began_ns = quickest(gpu.ticks)
        self.passed, self.passed_ns = 0, 0

    def host_ns(self, ticks: int) -> int:
        """The host's time as the GPU's clock read `ticks`."""
        since = (ticks - self.origin) & self.wrap
        if since > self.passed:
            now, host_ns = quickest(self.gpu.ticks)
            self.passed, self.passed_ns = (now - self.origin) & self.wrap, host_ns - self.began_ns
        return self.began_ns + since * self.passed_ns // self.passed


class Ticks:
    """Host memory for `TICKS` readings of a GPU's clock, freed once no reading of it is kept."""

    _finalizing = staticmethod(sys.is_finalizing)

    def __del__(self) -> None:
        if not self._finalizing():
            self.context.free(self.address)

    def __init__(self, context: ze.Context) -> None:
        self.context, self.left = context, TICKS
        self.address = context.host_memory(TICKS * ctypes.sizeof(ctypes.c_uint64))

    def queued(self, queue: ze.Queue) -> Callable[[], int]:
        """Queue the write of one reading, and return what reads it once the queue has passed it."""
        self.left -= 1
        address = self.address + self.left * ctypes.sizeof(ctypes.c_uint64)
        queue.timestamp(address)

        def reading(held: Ticks = self) -> int:
            queue.sync()
            return ctypes.c_uint64.from_address(address).value

        return reading


class IntelStream(CardStream["IntelGPUDevice", IntelEvent], LevelZeroStream, Clocked):
    """An immediate command list on an Intel GPU's compute engine."""

    def __init__(self, device: IntelGPUDevice, queue: ze.Queue) -> None:
        super().__init__(device, IntelEvent, device.allocated_bytes, device.waiter)
        self.queue = queue
        self._ticks: Ticks | None = None

    def _follow(self, event: IntelEvent) -> None:
        self.queue.wait(event.native)

    def _reading(self) -> Callable[[], int]:
        if (ticks := self._ticks) is None or not ticks.left:
            ticks = self._ticks = Ticks(self.device.context)
        return ticks.queued(self.queue)

    def copy(self, kind: CopyKind, target: int, origin: int, nbytes: int) -> None:
        self.clocked("", partial(self.queue.copy, target, origin, nbytes), stage=kind.name, nbytes=nbytes)

    def mark(self) -> Callable[[], int]:
        clock, reading = self.device.clock, self._reading()
        return lambda: clock.host_ns(reading())


class _Storage(TensorStorage):
    """Memory given back to its context when its last view dies. A launch that reads it holds the tensor until a marker
    after the launch has run, so it is never freed under work that reads it. A process that is exiting gives nothing
    back, since the driver frees every allocation of a context."""

    _finalizing = staticmethod(sys.is_finalizing)

    def __del__(self) -> None:
        if self.address and not self._finalizing():
            self.context.free(self.address)

    def __init__(self, context: ze.Context, nbytes: int) -> None:
        self.context, self.address = context, 0
        super().__init__(context.device_memory(nbytes))


class IntelTensor[E: Scalar, R: Rank = Rank](CardTensor[E, R, _Storage, "IntelGPUDevice"]):
    """Memory of an Intel GPU."""


class IntelGPUDevice(CardDevice[IntelStream, IntelTensor], LevelZeroDevice):
    """One Intel GPU of a Level Zero driver: its context, its queues and the kernels of its programs."""

    default_backend = backend
    tensor = IntelTensor

    @cached_property
    def clock(self) -> Clock:
        return Clock(self.gpu)

    @property
    def toolchain(self) -> str:
        return f"{spirv.version()} to SPIR-V, Level Zero driver {self.gpu.driver_version}"

    def __init__(self, adapter: Adapter, alias: int) -> None:
        if not isinstance(adapter.target, Intel) or (ordinal := adapter.ordinal) is None:
            raise TypeError(
                f"{adapter.name} is not an Intel GPU with a Level Zero ordinal, so Level Zero cannot open it"
            )
        super().__init__(adapter, alias)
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

    def _hold(self, nbytes: int) -> _Storage:
        self._allocated += nbytes
        return _Storage(self.context, nbytes)

    def _open(self) -> IntelStream:
        return IntelStream(self, self.context.queue())

    def load(self, program: Program) -> ze.Kernel:
        with self._kernels_lock:
            if (kernel := self._kernels.get(program.key)) is None:
                with announced(COMPILES, program.name, "driver build"):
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
