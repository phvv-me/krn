"""The device clock behind each measurement: the cache flush before a sample, the synchronization around a call, and the
device busy time of a call. CUDA flushes with a memset of max(256 MiB, 4 x L2), synchronizes the context and reads its
kernels and copies from a CUPTI window; Metal fills a private buffer, waits on the queue and reads the GPU stamps of the
command buffers krn submitted; the CPU reads a large array and keeps the host clock."""

import warnings
from abc import abstractmethod
from collections.abc import Callable
from functools import cache
from typing import TYPE_CHECKING, ClassVar

import numpy as np
from kbench.protocol import Flush
from kbench.timers import Timer as HostTimer
from patos import Registry

from ...errors import TargetError
from ...hw.enums import DeviceKind, Vendor
from ..enums import Activity
from ..exceptions import FeatureUnavailable, MissingPermission, PermissionRefusal
from ..profiler import Profiler
from ..trace import busy_ns

try:
    from cuda.bindings import driver as cu
    from cuda.core import Device as CoreDevice

    from ..._internals.cuda.status import check
except ImportError:  # no CUDA on this host: the CUDA timer is never selected, and this module still imports
    cu = CoreDevice = check = None

try:
    import Foundation
    import Metal
except ImportError:  # no PyObjC Metal on this host: the Metal timer is never selected
    Foundation = Metal = None

if TYPE_CHECKING:
    from krn.runtime.api import Device

MiB = 2**20
_CUDA_FLUSH_FLOOR = 256 * MiB
_CUDA_FLUSH_L2_MULTIPLE = 4
_METAL_FLUSH_BYTES = 512 * MiB
_CPU_FLUSH_BYTES = 256 * MiB


def ordinal(device: Device) -> int:
    """The CUDA-visible ordinal the driver and CUPTI address the device by."""
    if device.ordinal is None:
        raise TargetError(
            "device ordinal",
            device.adapter.name,
            "the driver lists no ordinal for this device",
            "profile a listed device",
        )
    return device.ordinal


def _busy(work: Callable[[], None], *, activities: Activity, device_index: int) -> int:
    """The busy time of the kernels and copies that one run of `work` issued, read from a native activity window."""
    _, profile = Profiler.capture(work, activities=activities, device_index=device_index)
    return busy_ns((record.start_ns, record.end_ns) for record in (*profile.kernels, *profile.memcpys))


class Timer(Registry, HostTimer):
    """The clock of one device, selected per device as the profiler selects its tracer. `activities` names the kinds its
    device window collects, and `flush_kind` says what its flush did. It is kbench's host timer for krn's device."""

    activities: ClassVar[Activity] = Activity(0)
    flush_kind: ClassVar[Flush]

    @property
    def device_timed(self) -> bool:
        """Whether a device window times a call on this device; a timer with no window reports host time only."""
        return False

    @classmethod
    @abstractmethod
    def accepts(cls, device: Device) -> bool:
        """Whether this timer times `device`."""

    @classmethod
    @cache
    def for_device(cls, device: Device) -> Timer:
        """The timer of `device`, the first registered one that accepts it, built once for that device."""
        return cls.first_available(lambda impl: impl.accepts(device))(device)

    def __init__(self, device: Device) -> None:
        self._device = device

    @abstractmethod
    def flush(self) -> None:
        """Evict the caches that the next sample would otherwise find warm."""

    @abstractmethod
    def synchronize(self) -> None:
        """Return once every operation queued on the device has completed."""

    def device_ns(self, work: Callable[[], None]) -> int | None:
        """The device busy time of one run of `work`, read from a window around it; None with no window."""
        return None


class CUDATimer(Timer):
    """A CUDA device: a memset of max(256 MiB, 4 x L2) flushes the caches, and the context synchronizes. Device time
    is the busy time of the kernels and copies in a CUPTI window, read in its own loop, since tracing perturbs host
    time."""

    activities = Activity.DEFAULT
    flush_kind = Flush.MEMSET

    @classmethod
    def accepts(cls, device: Device) -> bool:
        return device.adapter.vendor is Vendor.NV and device.kind is DeviceKind.GPU

    def __init__(self, device: Device) -> None:
        super().__init__(device)
        if cu is None or CoreDevice is None or check is None:
            raise TargetError("CUDA timer", device.adapter.name, "cuda-core is not installed", 'install "krn[nvidia]"')
        self._driver, self._check = cu, check  # narrowed here, where the guard above proves the imports present
        self._index = ordinal(device)
        core = CoreDevice(self._index)
        core.set_current()
        self._nbytes = max(_CUDA_FLUSH_FLOOR, _CUDA_FLUSH_L2_MULTIPLE * core.properties.l2_cache_size)
        self._stream = core.create_stream()
        self._buffer = core.allocate(self._nbytes, stream=self._stream)
        self._windowed = self._probe_window()

    @property
    def device_timed(self) -> bool:
        return self._windowed

    def _probe_window(self) -> bool:
        """Whether CUPTI grants the activity window. A refusal is warned once, and samples then carry host time only."""
        try:
            _busy(lambda: None, activities=self.activities, device_index=self._index)
        except TargetError as refused:
            kind = MissingPermission if isinstance(refused, PermissionRefusal) else FeatureUnavailable
            warnings.warn(kind(refused.feature, refused.reason, refused.instead), stacklevel=2)
            return False
        return True

    def flush(self) -> None:
        status = self._driver.cuMemsetD8Async(int(self._buffer.handle), 0, self._nbytes, self._stream.handle)[0]
        self._check(status, "cuMemsetD8Async")
        self.synchronize()

    def synchronize(self) -> None:
        self._check(self._driver.cuCtxSynchronize()[0], "cuCtxSynchronize")

    def device_ns(self, work: Callable[[], None]) -> int | None:
        return _busy(work, activities=self.activities, device_index=self._index)


class MetalTimer(Timer):
    """A Metal GPU: a fill of a 512 MiB private buffer flushes the caches, and device time is the busy time of the
    kernels whose command buffers the profiler observed. Apple Silicon has one GPU, the system default device."""

    activities = Activity.KERNEL
    flush_kind = Flush.FILL

    @classmethod
    def accepts(cls, device: Device) -> bool:
        return device.adapter.vendor is Vendor.APPLE and device.kind is DeviceKind.GPU

    @property
    def device_timed(self) -> bool:
        return True

    def __init__(self, device: Device) -> None:
        super().__init__(device)
        if Metal is None or Foundation is None:
            raise TargetError(
                "Metal timer", device.adapter.name, "PyObjC Metal is not installed", 'install "krn[apple]"'
            )
        mtl = Metal.MTLCreateSystemDefaultDevice()
        if mtl is None:
            raise TargetError("Metal timer", device.adapter.name, "no system default Metal device", "run on a Mac GPU")
        self._queue = mtl.newCommandQueue()
        buffer = mtl.newBufferWithLength_options_(_METAL_FLUSH_BYTES, Metal.MTLResourceStorageModePrivate)
        if buffer is None:
            raise TargetError(
                "Metal timer", device.adapter.name, "no Metal buffer for the cache flush", "free GPU memory"
            )
        self._buffer = buffer
        self._whole = Foundation.NSMakeRange(0, _METAL_FLUSH_BYTES)

    def flush(self) -> None:
        command = self._queue.commandBuffer()
        encoder = command.blitCommandEncoder()
        encoder.fillBuffer_range_value_(self._buffer, self._whole, 0)
        encoder.endEncoding()
        command.commit()
        command.waitUntilCompleted()

    def synchronize(self) -> None:
        self._device.sync()

    def device_ns(self, work: Callable[[], None]) -> int | None:
        return _busy(work, activities=self.activities, device_index=0)


class CPUTimer(Timer):
    """A CPU: a read of a 256 MiB array flushes the caches, and a call returns once it has finished, so the host
    clock is the clock of the work."""

    flush_kind = Flush.READ

    @classmethod
    def accepts(cls, device: Device) -> bool:
        return device.kind is DeviceKind.CPU

    def __init__(self, device: Device) -> None:
        super().__init__(device)
        self._array = np.ones(_CPU_FLUSH_BYTES, dtype=np.uint8)

    def flush(self) -> None:
        self._array.sum(dtype=np.uint64)

    def synchronize(self) -> None:
        """A CPU call returns when it has finished, so there is nothing to wait for."""
