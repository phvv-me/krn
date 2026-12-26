import time
from collections.abc import Callable, Iterable
from functools import partial
from typing import TYPE_CHECKING

import numpy as np
import psutil

from ..._devices.allocation import Allocation, Provider
from ...exceptions.program import ExpectedLaunches
from ...frontend.tile import Rank
from ...runtime import held_calls
from ...runtime.api import Event, HostArgument, Stream
from ...runtime.completion import Completion
from ...runtime.permission import OWNED, Permission
from ...runtime.storage import TensorStorage
from ...types.numbers.scalar import Scalar
from ..jit import host
from ..layout import Lowering
from ..runtime import COPY_OUT, SharedDevice, SharedTensor, span_of
from .backend import backend
from .graph import active, refuse_capture

if TYPE_CHECKING:
    from ... import Tensor
    from ...exceptions.program import PendingLaunch
    from ...hw.devices.base import Adapter


class CPUEvent(Completion):
    """A point in the order of the CPU stream. Its work ran on the calling thread before the event was made. The
    failures of the launches before it are settled when the event is first read, so a wait, a read or a sync reaches
    them."""

    @property
    def error(self) -> BaseException | None:
        self._settle()
        return self._error

    def __init__(self, pending: Callable[[], BaseException | None] | None = None) -> None:
        super().__init__()
        self._at = time.perf_counter()
        self._pending = pending
        if pending is None:
            self.resolve()

    def _finish(self) -> None:
        self._settle()
        if self._error is not None:
            raise self._error

    def _settle(self) -> None:
        if not self._done and self._pending is not None:
            self.resolve(self._pending())

    def done(self) -> bool:
        self._settle()
        return self._done

    def elapsed_since(self, earlier: Event) -> float:
        if not isinstance(earlier, CPUEvent):
            raise TypeError(f"a CPU event measures time from a CPU event, not {type(earlier).__name__}")
        return (self._at - earlier._at) * 1e3

    def subscribe(self, callback: Callable[[], None]) -> bool:
        self._settle()
        return super().subscribe(callback)

    def wait(self, timeout: float | None = None) -> None:
        self._settle()
        super().wait(timeout)


class CPUStream(Stream):
    """An in-order queue on the CPU device. A launch runs when it is made, so the stream holds no work, only the error
    buffers of the launches that can fail, until a marker settles them."""

    @property
    def capturing(self) -> bool:
        recording = active.get()
        return recording is not None and recording.stream is self

    @property
    def device(self) -> CPUDevice:
        return self._device

    def __init__(self, device: CPUDevice) -> None:
        self._device = device
        self._expected = ExpectedLaunches()

    def expect(self, launch: PendingLaunch) -> None:
        self._expected.expect(launch)

    def keep_launch(self, name: str, arguments: tuple[HostArgument, ...], nbytes: int = 0) -> None:
        """Nothing to hold: the launch has read its arguments when it returned."""

    def launched(self) -> Event:
        return self.record()

    def pending_launches(self) -> tuple[str, ...]:
        return ()

    def produced(self, arguments: Iterable[HostArgument]) -> None:
        """Make this stream the producer of each CPU tensor the arguments pass, so a read of it settles this stream."""
        for argument in arguments:
            if isinstance(argument, CPUTensor):
                argument.producer = self

    def record(self) -> Event:
        refuse_capture(self.device, "a marker")
        return CPUEvent(partial(self._expected.settle, self._expected.cover()))

    def release(self) -> None:
        """Nothing to release, since no launch is held."""

    def sync(self) -> None:
        refuse_capture(self.device, "a sync")
        super().sync()

    def wait(self, event: Event) -> None:
        held_calls.spoil()
        refuse_capture(self.device, "a wait on an event")
        event.wait()


class _Storage(TensorStorage):
    """The bytes of one allocation, which never move."""

    def __init__(self, allocation: Allocation, data: np.ndarray, permission: Permission = OWNED) -> None:
        super().__init__(allocation, data.ctypes.data, permission)
        self.data = data


class CPUTensor[E: Scalar, R: Rank = Rank](SharedTensor[E, R, _Storage, "CPUDevice"]):
    """Host memory on the CPU device. A transpose or a reshape is a view over the same bytes."""

    @property
    def contents(self) -> np.ndarray:
        refuse_capture(self.device, "a host copy")
        return self._storage.data[self._view.start : self._view.end]


class CPUDevice(SharedDevice[CPUStream, CPUTensor]):
    """The host CPU: its memory, and the streams a launch queues on, which all run in the calling thread."""

    default_backend = backend
    lowering = Lowering.CPU
    memory = "cpu"
    provider = Provider.HOST
    tensor = CPUTensor

    @property
    def toolchain(self) -> str:
        layout = host()
        return f"llvmlite {layout.llvmlite_version} with LLVM {layout.llvm_version} for {layout.cpu} ({layout.triple})"

    def __init__(self, adapter: Adapter, alias: int, generation: int) -> None:
        super().__init__(adapter, alias, generation)
        self._default_stream = self._open()

    def _hold(self, nbytes: int, allocation: Allocation) -> _Storage:
        self._allocated += nbytes
        return _Storage(allocation, np.empty(nbytes, np.uint8))

    def _open(self) -> CPUStream:
        return CPUStream(self)

    def _share(self, array: np.ndarray, allocation: Allocation, permission: Permission) -> _Storage:
        return _Storage(allocation, span_of(array, array.nbytes), permission)

    def copy_out(self, destination: np.ndarray, source: Tensor) -> Event:
        """The span of `source` written back over the array `_upload` copied it from, after its producer settles."""
        held_calls.spoil()
        origin = self._own(source, COPY_OUT)
        if origin.producer is not None:
            origin.producer.record().wait()
        span_of(destination, origin.nbytes)[:] = origin.contents
        return CPUEvent()

    def release_idle(self) -> None:
        """The CPU place keeps no idle buffers: a dropped tensor's memory goes back to the allocator."""

    def resident_bytes(self) -> int:
        """The host memory the process holds now, its resident set, of which the CPU place's tensors are part."""
        return psutil.Process().memory_info().rss


DEVICE = CPUDevice
