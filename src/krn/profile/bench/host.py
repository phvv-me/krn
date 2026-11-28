"""krn's host for the benchmark harness: the facts of its device that every row names, the device timer every language
shares on it, and the device clock that times krn's own launches. `default_host` is registered under the `kbench.hosts`
entry point group, so kbench times every language on this device."""

import os
from collections.abc import Callable
from contextlib import suppress
from functools import cache, cached_property
from pathlib import Path

from kbench.callee import Callee
from kbench.host import NV, Host, Machine, cpu_name, gpu_name
from kbench.languages import Clock, get
from kbench.placement import Call, Probe, RanOn
from kbench.profile import Capture, Kernel, Window

from ...errors import ProbeError
from ...frontend.tensor import Tensor
from ...hw.enums import DeviceKind, Vendor
from ...hw.host import CPU
from ...runtime.api import Device
from ...runtime.api import device as default_device
from ...runtime.launcher import take_launch_device
from ..enums import Activity
from ..profiler import Profiler
from ..trace import busy_ns
from .callee import InProcess
from .cpu_timer import CPUTimer
from .cuda_timer import CUDATimer
from .metal_timer import MetalTimer
from .timers import Timer

# the timers a host chooses among, the first that accepts its device
TIMERS: tuple[type[Timer], ...] = (CUDATimer, MetalTimer, CPUTimer)


class KrnHost(Host):
    """The host of one krn device. Its languages share the device's timer, and krn's own kernels are timed on the device
    clock of their launches, which only krn can read."""

    def __init__(self, device: Device) -> None:
        self._device = device

    @cached_property
    def machine(self) -> Machine:
        kind, name = self._device.kind, self._device.adapter.name
        vendor = self._device.adapter.vendor.name.lower()
        cpu = CPU.detect()
        return Machine(
            arch=self._device.target.arch,
            cpu=cpu_name(cpu.name, cpu.logical_cores),
            gpu=gpu_name(vendor, name) if kind is DeviceKind.GPU else None,
            index=(self._device.ordinal or 0) if kind is DeviceKind.GPU else None,
            kind=str(kind),
            memory_bytes=_memory_bytes(self._device),
            name=name,
            vendor=vendor,
            hardware_id=self._device.adapter.token,
        )

    @property
    def timer(self) -> Timer:
        return timer_of(self._device)

    def callee(self, language: str, timed: Callable[[], None]) -> Callee[None]:
        if get(language).clock is Clock.KRN:
            return InProcess(timed, self.timer, self.guard)
        return super().callee(language, timed)

    def probe(self, language: str) -> Probe:
        if get(language).clock is Clock.KRN:
            return KrnProbe()
        return super().probe(language)

    def profile(self, language: str, callee: Callee[None], artifact: Path | None) -> Window:
        """krn's own window for a krn call on a device with no CUPTI, else the host's window."""
        if isinstance(callee, InProcess) and callee.device_timed and self.machine.vendor != NV:
            return KrnWindow().window(callee, artifact)
        return super().profile(language, callee, artifact)


class KrnWindow(Capture):
    """The window krn's profiler opens around one krn call: each kernel the call launched, with its device time, the
    threads it started, the shared memory a block reserves and its wait between submit and start. The wall time is a
    plain call's host time, since the window's own setup would inflate the time of a timed call."""

    def window(self, callee: Callee[None], artifact: Path | None) -> Window:
        wall_ns = callee.call(device=False).host_ns
        _, profile = Profiler.capture(lambda: callee.call(device=False), activities=Activity.KERNEL)
        if artifact is not None:
            artifact.parent.mkdir(parents=True, exist_ok=True)
            profile.save(artifact)
        kernels = tuple(
            Kernel(
                duration_ns=kernel.duration_ns,
                name=kernel.name,
                occupancy_pct=kernel.occupancy_pct or 0.0,
                registers=kernel.registers,
                shared_bytes=kernel.static_shared_mem,
                threads=kernel.threads,
                wait_ns=kernel.wait_ns,
            )
            for kernel in profile.kernels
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


def _memory_bytes(device: Device) -> int:
    """The memory the size rule budgets against: the physical RAM on Apple, where the GPU shares it, else the device's
    own total, which the probe reads from the card."""
    if device.adapter.vendor == Vendor.APPLE:
        return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    if (total := device.adapter.memory.total) is None:
        raise ProbeError(
            f"{device.adapter.name} reports no memory total for the size rule",
            "Instead: make its driver and management library readable by this process",
        )
    return total
