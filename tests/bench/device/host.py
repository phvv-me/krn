import logging
import os
from collections.abc import Callable
from contextlib import suppress
from functools import cached_property

from kbench.callee import Callee, Guard, Metered, Synchronized
from kbench.capacity import CPUAllocation, shared_memory_budget
from kbench.host import Host, Machine, gpu_name, local_cpu_name
from kbench.languages import Clock, get
from kbench.light import Peak
from kbench.placement import Call, Probe, RanOn
from kbench.protocol import Conditions
from kbench.timers import Timer

from krn.errors import ProbeError, TargetError
from krn.frontend.tensor import Tensor
from krn.hw.enums import DeviceKind
from krn.hw.host import Limits
from krn.runtime.api import Device
from krn.runtime.api import device as default_device
from krn.runtime.launcher import take_launch_device

from .peaks import Sustained, peak_of, raised
from .sensors import during
from .timers import AppleTimer, QueueTimer, timer_of

log = logging.getLogger(__name__)


class InProcess(Synchronized):
    """A krn call on the host clock, which Apple's timer can also time on the device."""

    @property
    def device_timed(self) -> bool:
        return isinstance(self._timer, AppleTimer)


class GPUWindows(Guard):
    """Read counters at window boundaries without polling individual calls."""

    def __init__(self, device: Device) -> None:
        self.device = device

    def cool(self) -> None:
        pass

    def observe(self) -> None:
        pass

    def conditions(self) -> Conditions:
        return Conditions()

    def meter[T](self, work: Callable[[], T]) -> tuple[T, Metered]:
        results: list[T] = []
        sensors = during(self.device.adapter, lambda: results.append(work()))
        clock = sensors.clock_mhz
        mode = "residency" if sensors.clock_residency is not None else "endpoint"
        return results[0], Metered(
            joules=sensors.energy_j if sensors.window_s is not None else None,
            clock_mhz=clock,
            off_share=None,
            clock_mode=mode if clock is not None else None,
        )


class KrnHost(Host):
    """The host of one krn device, whose timer all its languages share."""

    def __init__(self, device: Device) -> None:
        self._device = device

    @cached_property
    def guard(self) -> Guard | None:
        return GPUWindows(self._device) if self._device.kind is DeviceKind.GPU else None

    @cached_property
    def machine(self) -> Machine:
        kind, name = self._device.kind, self._device.adapter.name
        limits = Limits.detect() if kind is DeviceKind.CPU else None
        vendor = self._device.adapter.vendor.name.lower()
        return Machine(
            arch=self._device.target.arch,
            cpu=local_cpu_name(),
            gpu=gpu_name(vendor, name) if kind is DeviceKind.GPU else None,
            index=(self._device.ordinal or 0) if kind is DeviceKind.GPU else None,
            kind=str(kind),
            memory_bytes=_memory_bytes(self._device, limits),
            cpu_allocation=CPUAllocation(
                usable_cpus=limits.usable_cpus,
                affinity=tuple(sorted(limits.cpu_affinity)) if limits.cpu_affinity is not None else None,
                quota=limits.cpu_quota,
            )
            if limits is not None
            else None,
            name=name,
            vendor=vendor,
            hardware_id=self._device.adapter.token,
            driver=self._device.adapter.driver,
        )

    @property
    def timer(self) -> Timer:
        return timer_of(self._device)

    @cached_property
    def peak(self) -> Peak | None:
        """The speed of light of the GPU, or None on a CPU place, which no peak table bounds.

        It is the device's published peaks raised by what two krn kernels sustain on it, measured once at the first
        call, which a session makes before it times a row. An environment whose toolchain cannot compile krn's kernels
        for the device (a competitor's, with an older libNVVM) keeps the published peaks alone, and the log says so."""
        if self._device.kind is not DeviceKind.GPU or isinstance(self.timer, QueueTimer):
            return None
        published = self._device.adapter.peak
        try:
            return peak_of(raised(published, Sustained(self._device, self.timer).rates()))
        except TargetError as error:
            name = self._device.adapter.name
            log.warning("the peak of %s is its published one, since its probe did not compile: %s", name, error)
            return peak_of(published)

    def callee(self, language: str, timed: Callable[[], None]) -> Callee[None]:
        if get(language).clock is Clock.KRN:
            return InProcess(timed, self.timer, guard=self.guard)
        return super().callee(language, timed)

    def probe(self, language: str) -> Probe:
        if get(language).clock is Clock.KRN:
            return KrnProbe()
        return super().probe(language)


class KrnProbe(Probe):
    """Where a krn call ran: the device of the tensor it returned, else the device its last launch ran on, which the
    runtime records at each launch, so a kernel that returns None or writes an out parameter still names its device."""

    def ran_on[**P, R](self, call: Call[P, R]) -> RanOn:
        launched = take_launch_device()
        device = _tensor_device(call.output) if isinstance(call.output, Tensor) else None
        if device is None:
            device = launched
        return RanOn.UNKNOWN if device is None else RanOn.of_kind(device.kind)


def default_host() -> Host:
    """The host of the default device, which kernels launch on."""
    return KrnHost(default_device())


def _tensor_device(tensor: Tensor) -> Device | None:
    """The device a device tensor lives on, None for a host tensor, which names no device."""
    with suppress(TypeError):
        return tensor.device
    return None


def _memory_bytes(device: Device, limits: Limits | None) -> int:
    """The memory the size rule budgets against: the share of the host's that the harness leaves on a CPU and on an
    integrated GPU (Apple, NVIDIA Thor and GB10), whose allocations are host memory, else the device's own total, which
    the probe reads from the card. Thor's driver reported its 122 GB as the card's own, so a convolution cell took
    55 GB of harness arrays and 69 GB of device allocations and the kernel killed the session (2026-12-21)."""
    if device.adapter.integrated:
        return shared_memory_budget(os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"))
    if (total := device.adapter.memory.total) is None:
        raise ProbeError(
            f"{device.adapter.name} reports no memory total for the size rule",
            "Instead: make its driver and management library readable by this process",
        )
    if limits is not None:
        return shared_memory_budget(min(limits.memory_bytes or total, total))
    return total
