import logging
import os
from collections.abc import Callable
from contextlib import nullcontext, suppress
from functools import cache, cached_property
from pathlib import Path

from kbench.callee import Callee, Guard, Metered
from kbench.capacity import CPUAllocation, shared_memory_budget
from kbench.host import Host, Machine, gpu_name, local_cpu_name
from kbench.languages import Clock, get
from kbench.light import Peak
from kbench.placement import Call, Probe, RanOn
from kbench.profile import Kernel, ProfileUnavailable, Window, launch_threads
from kbench.protocol import Conditions, Flush

from ..._internals.dataclass import value
from ...errors import ProbeError, TargetError
from ...frontend.tensor import Tensor
from ...hw.enums import DeviceKind, Vendor
from ...hw.host import Limits
from ...runtime.api import Device
from ...runtime.api import device as default_device
from ...runtime.launcher import take_launch_device
from ...tracing import Trace, trace
from ..bottleneck.report import ProfileReport
from ..profiler import Profiler
from ..trace import busy_ns
from .callee import InProcess
from .cpu_timer import CPUTimer
from .cuda_timer import CUDATimer
from .metal_timer import MetalTimer
from .peaks import Sustained, peak_of
from .timers import Timer


class QueueTimer(Timer):
    """Time complete GPU work on the host when no device profiler is available."""

    flush_kind = Flush.NONE

    @classmethod
    def accepts(cls, device: Device) -> bool:
        return device.kind is DeviceKind.GPU and device.adapter.vendor in (Vendor.AMD, Vendor.INTEL)

    def __init__(self, device: Device) -> None:
        self._device = device
        self._nbytes = 0

    def synchronize(self) -> None:
        self._device.sync()

    def flush(self) -> None:
        """Leave the cache untouched as reported by flush_kind."""


TIMERS: tuple[type[Timer], ...] = (CUDATimer, MetalTimer, QueueTimer, CPUTimer)

log = logging.getLogger(__name__)


@value
class GPUReading(Metered):
    clock_mode: str | None = None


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

        def run() -> None:
            results.append(work())

        sensors = self.device.adapter.during(run)
        clock = sensors.clock_mhz
        mode = "residency" if sensors.clock_residency is not None else "endpoint"
        return results[0], GPUReading(
            joules=sensors.energy_j if sensors.window_s is not None else None,
            clock_mhz=clock,
            off_share=None,
            clock_mode=mode if clock is not None else None,
        )


class KrnHost(Host):
    """The host of one krn device. Its languages share the device's timer, and krn's own kernels are timed on the device
    clock of their launches, which only krn can read."""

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
            return peak_of(published.raised_by(Sustained(self._device, self.timer).rates()))
        except TargetError as error:
            name = self._device.adapter.name
            log.warning("the peak of %s is its published one, since its probe did not compile: %s", name, error)
            return peak_of(published)

    def callee(self, language: str, timed: Callable[[], None]) -> Callee[None]:
        if get(language).clock is Clock.KRN:
            return InProcess(timed, self.timer, self.guard)
        return super().callee(language, timed)

    def probe(self, language: str) -> Probe:
        if get(language).clock is Clock.KRN:
            return KrnProbe()
        return super().probe(language)

    def profile(self, language: str, callee: Callee[None], artifact: Path | None) -> Window:
        """Capture in-process CUDA work or a launch on krn's Metal queue."""
        cuda = self._device.adapter.vendor is Vendor.NV
        if get(language).clock is Clock.CHILD or not (cuda or (isinstance(callee, InProcess) and callee.device_timed)):
            return super().profile(language, callee, artifact)

        wall_ns = None if cuda else callee.call(device=False).host_ns
        own_trace = get(language).clock is Clock.KRN and Trace.current() is None
        try:
            with trace(retain=False) if own_trace else nullcontext():
                _, profile = Profiler.capture(lambda: callee.call(device=False), device=self._device)
        except TargetError as error:
            raise ProfileUnavailable(str(error)) from error
        if artifact is not None:
            artifact.parent.mkdir(parents=True, exist_ok=True)
            profile.save(artifact)
        kernels = tuple(
            Kernel(
                duration_ns=kernel.duration_ns,
                name=kernel.name,
                occupancy_pct=kernel.block_fill_pct if cuda else kernel.occupancy_pct or 0.0,
                registers=kernel.registers,
                shared_bytes=kernel.static_shared_mem + kernel.dynamic_shared_mem,
                threads=launch_threads(kernel.grid, kernel.block) if cuda else kernel.threads,
                wait_ns=kernel.wait_ns,
            )
            for kernel in profile.kernels
        )
        if wall_ns is None:
            return Window(
                bound=ProfileReport.from_profile(profile, iterations=1, peak_bandwidth_gbps=0.0).bound.value,
                gpu_ns=sum(kernel.duration_ns for kernel in kernels),
                kernels=kernels,
                wall_ns=profile.windows[0].wall_ns,
            )
        busy = busy_ns((kernel.start_ns, kernel.end_ns) for kernel in profile.kernels)
        return Window(bound=None, gpu_ns=busy, kernels=kernels, wall_ns=wall_ns)


class KrnProbe(Probe):
    """Where a krn call ran: the device of the tensor it returned, else the device its last launch ran on, which the
    runtime records at each launch, so a kernel that returns None or writes an out parameter still names its device."""

    def ran_on[**P, R](self, call: Call[P, R]) -> RanOn:
        launched = take_launch_device()
        device = _tensor_device(call.output) if isinstance(call.output, Tensor) else None
        if device is None:
            device = launched
        return RanOn.UNKNOWN if device is None else RanOn.of_kind(device.kind)


@cache
def timer_of(device: Device) -> Timer:
    """The timer of `device`, the first of `TIMERS` that accepts it, built once for that device."""
    return next(kind for kind in TIMERS if kind.accepts(device))(device)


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
