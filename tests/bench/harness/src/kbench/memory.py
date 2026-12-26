"""The device memory a process holds, read from its driver and sampled while a case runs. On NVIDIA it is the NVML used
memory of this pid, read through cuda-core's system layer, the binding krn's telemetry reads. On Apple it is
`currentAllocatedSize` of the default Metal device, which counts only this process's allocations. A `Watch` samples the
memory about every millisecond on a thread and reports the peak above the level the process held when it began."""

import logging
import os
import threading
from abc import ABC, abstractmethod
from contextlib import suppress

try:
    from cuda.bindings.nvml import InsufficientSizeError
    from cuda.core import Device as CoreDevice
    from cuda.core import system
except ImportError:
    CoreDevice = system = InsufficientSizeError = None

try:
    import Metal
except ImportError:
    Metal = None

ATTEMPTS = 100
INTERVAL_S = 0.001


class DeviceMemory(ABC):
    """The device memory a process holds, as its driver reports it."""

    @abstractmethod
    def used_bytes(self) -> int:
        """The device memory this process holds now, in bytes."""

    def watch(self) -> Watch:
        """A watch whose baseline is read now and which samples until it stops."""
        return Watch(self)


class NvidiaMemory(DeviceMemory):
    """The NVML used memory of this process on one card. The card is found by its PCI bus, since NVML's indices ignore
    CUDA_VISIBLE_DEVICES. A process NVML does not list holds no context, so it holds 0 bytes; where the driver gives no
    per-process figure, the card's device-wide used memory is read instead."""

    def __init__(self, index: int) -> None:
        if CoreDevice is None or system is None:
            raise RuntimeError("the NVIDIA memory reader needs cuda-core")
        bus = _bus(CoreDevice(index).pci_bus_id)
        devices = (system.Device(index=position) for position in range(system.get_num_devices()))
        if (device := next((d for d in devices if _bus(d.pci_bus_id) == bus), None)) is None:
            raise RuntimeError(f"NVML lists no card at PCI bus {bus}")
        self._device = device

    def _processes(self) -> list[system.ProcessInfo]:
        """The processes on the card, asked again where one joined between NVML's count and its list."""
        for _ in range(ATTEMPTS):
            with suppress(InsufficientSizeError):
                return self._device.compute_running_processes
        return self._device.compute_running_processes

    def used_bytes(self) -> int:
        own = next((process for process in self._processes() if process.pid == os.getpid()), None)
        if own is None:
            return 0
        return self._device.memory_info.used if own.used_gpu_memory is None else own.used_gpu_memory


class MetalMemory(DeviceMemory):
    """The bytes this process has allocated on the default Metal device, `currentAllocatedSize`."""

    def __init__(self) -> None:
        if Metal is None:
            raise RuntimeError("the Metal memory reader needs PyObjC Metal")
        if (device := Metal.MTLCreateSystemDefaultDevice()) is None:
            raise RuntimeError("no system default Metal device")
        self._device = device

    def used_bytes(self) -> int:
        return int(self._device.currentAllocatedSize())


log = logging.getLogger(__name__)
READ_ERRORS: tuple[type[Exception], ...] = () if system is None else (system.NvmlError,)


class Watch:
    """The device memory a process holds over one stretch of work. Its baseline is read when it is made, then a thread
    reads the memory every millisecond until `stop`, keeping the largest reading. `peak_bytes` is that largest reading
    less the baseline, so the memory held before the stretch, such as a CUDA context, does not count, and None when a
    reading failed, whose error `stop` logs."""

    def __init__(self, memory: DeviceMemory) -> None:
        self._memory = memory
        self._base = memory.used_bytes()
        self._high = self._base
        self._done = threading.Event()
        self._error: Exception | None = None
        self._thread = threading.Thread(target=self._sample, daemon=True)
        self._thread.start()

    @property
    def peak_bytes(self) -> int | None:
        """The peak so far, which after `stop` is the peak of the stretch."""
        return None if self._error is not None else self._high - self._base

    def stop(self) -> None:
        """Stop the thread and take one last reading, or log the error a reading failed on.

        A second call does nothing, so the peak stays the stretch's."""
        if self._done.is_set():
            return
        self._done.set()
        self._thread.join()
        if self._error is not None:
            log.warning("device memory reading failed, so the peak is not known: %r", self._error)
            return
        self._observe()

    def _observe(self) -> None:
        self._high = max(self._high, self._memory.used_bytes())

    def _sample(self) -> None:
        try:
            while not self._done.wait(INTERVAL_S):
                self._observe()
        except READ_ERRORS as error:
            self._error = error


def _bus(pci: str) -> str:
    """The bus, device and function of a PCI id, without its domain, which CUDA and NVML write at different widths."""
    return pci.lower().partition(":")[2]
