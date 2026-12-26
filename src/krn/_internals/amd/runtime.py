import sys
import threading
import weakref
from typing import Self

from ..._devices.allocation import Allocation
from ...frontend.tile import Rank
from ...hw.devices.base import Adapter
from ...profile.enums import SpanKind
from ...runtime.completion import Marker, Waiter
from ...runtime.storage import TensorStorage
from ...types.numbers.scalar import Scalar
from ..jit import host
from ..layout import Lowering
from ..runtime import CardDevice, CardStream, CardTensor
from .backend import Program, Queue, backend
from .failure import FailureBuffers
from .hip import Copy, HIPError, hip

COPIES = {
    SpanKind.H2D: Copy.HOST_TO_DEVICE,
    SpanKind.D2H: Copy.DEVICE_TO_HOST,
    SpanKind.D2D: Copy.DEVICE_TO_DEVICE,
}


class HIPEvent(Marker):
    """A HIP event recorded on a stream, which times the device clock. HIP destroys it when it goes, or at exit, before
    HIP's own teardown."""

    fault = HIPError

    def __init__(self, stream: HIPStream) -> None:
        super().__init__(stream)
        stream.device.activate()
        self.handle = hip().event()
        weakref.finalize(self, hip().destroy_event, self.handle)
        hip().record(self.handle, stream.handle)

    def _reach(self) -> None:
        hip().finish(self.handle)

    def _since(self, earlier: Self) -> float:
        return hip().elapsed(earlier.handle, self.handle)

    def done(self) -> bool:
        return self._done or hip().passed(self.handle)


class HIPStream(CardStream["HIPDevice", HIPEvent], Queue):
    """A HIP stream. HIP destroys it when it goes, or at exit, before HIP's own teardown would report its signals as
    leaked."""

    device_timing = True

    @property
    def failures(self) -> FailureBuffers:
        return self._device.failures

    @property
    def handle(self) -> int:
        """The `hipStream_t` as an integer."""
        return self._handle

    @property
    def ordinal(self) -> int:
        return self._device.ordinal

    def __init__(self, device: HIPDevice, handle: int) -> None:
        super().__init__(device, HIPEvent, device.allocated_bytes, device.waiter)
        self._handle = handle
        weakref.finalize(self, hip().destroy_stream, handle)

    def _follow(self, event: HIPEvent) -> None:
        hip().wait(self._handle, event.handle)

    def copy(self, kind: SpanKind, target: int, origin: int, nbytes: int) -> None:
        hip().copy(target, origin, nbytes, COPIES[kind], self._handle)

    def function(self, program: Program) -> int:
        return self._device.function(program)


class _Storage(TensorStorage):
    """Memory freed when its last view dies; `hipFree` waits for the device's queued work first."""

    _finalizing = staticmethod(sys.is_finalizing)

    def __del__(self) -> None:
        if not self._finalizing():
            hip().free(self.address)


class HIPTensor[E: Scalar, R: Rank = Rank](CardTensor[E, R, _Storage, "HIPDevice"]):
    """Memory of an AMD GPU."""


class HIPDevice(CardDevice[HIPStream, HIPTensor]):
    """One AMD GPU through HIP's runtime: its streams, its memory and the code objects loaded into it. HIP keeps a
    current device a thread, so every call that addresses the device makes it current first (`activate`)."""

    default_backend = backend
    lowering = Lowering.CUDA
    memory = "hip"
    tensor = HIPTensor

    @property
    def ordinal(self) -> int:
        """The HIP ordinal the runtime addresses this card by."""
        return self._ordinal

    @property
    def toolchain(self) -> str:
        layout = host()
        return f"llvmlite {layout.llvmlite_version} with LLVM {layout.llvm_version}, COMGR, HIP {hip().version()}"

    def __init__(self, adapter: Adapter, alias: int, generation: int) -> None:
        if (ordinal := adapter.ordinal) is None:
            raise TypeError(f"{adapter.name} has no HIP ordinal, so no HIP device can open it")
        super().__init__(adapter, alias, generation)
        self._ordinal = ordinal
        self._functions: dict[str, int] = {}
        self._functions_lock = threading.Lock()
        self.failures = FailureBuffers()
        self.waiter = Waiter(f"krn-hip-waiter-{ordinal}")
        self._default_stream = self._open()

    def _hold(self, nbytes: int, allocation: Allocation) -> _Storage:
        self.activate()
        self._allocated += nbytes
        return _Storage(allocation, hip().allocate(nbytes))

    def _open(self) -> HIPStream:
        self.activate()
        return HIPStream(self, hip().stream())

    def activate(self) -> None:
        """Make this device the calling thread's current HIP device."""
        hip().use(self._ordinal)

    def function(self, program: Program) -> int:
        """The kernel of `program` on this card, loaded on the first call for its key and kept after. The card becomes
        the calling thread's, which the launch that follows needs."""
        self.activate()
        with self._functions_lock:
            if (found := self._functions.get(program.key)) is None:
                module = hip().load(program.image)
                found = self._functions[program.key] = hip().function(module, program.kernel.name)
            return found

    def launch_stream(self) -> HIPStream:
        self.activate()
        return super().launch_stream()

    def release_idle(self) -> None:
        """Free the idle failure buffers. HIP keeps nothing else for krn: a dropped tensor's memory is freed at once."""
        self.failures.release()

    def resident_bytes(self) -> int:
        """The card's memory in use.

        It counts other processes' too, so a retention reading compares two of them."""
        return hip().used(self._ordinal)


DEVICE = HIPDevice
