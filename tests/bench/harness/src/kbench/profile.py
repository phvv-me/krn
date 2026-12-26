"""Post-timing activity windows for standalone benchmark hosts."""

import hashlib
import math
import re
from abc import ABC, abstractmethod
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path

from ._values import value
from .callee import Callee
from .data import Cost

NS_PER_MS = 1e6
NAME_LIMIT = 80
ERROR_LIMIT = 400
MISSING_MAINBOARD = "mainboard is not installed, so there is no CUPTI window"
MISSING_CUPTI = "cupti-python is not installed in this environment, so there is no CUPTI window"
NO_ACTIVITY = "no device activity captured: absent evidence, not proof that nothing ran"
BUSY_ONLY = "the window names no kernels: busy time only"


def artifact_path(receipt: Path, nodeid: str) -> Path:
    """Give each parametrized pytest item its own portable filename beside its receipt."""
    label = re.sub(r"[^a-zA-Z0-9_.-]+", "-", nodeid).strip("-")[:120]
    suffix = hashlib.sha256(nodeid.encode()).hexdigest()[:16]
    return receipt.with_suffix(".profiles") / f"{label}-{suffix}.json"


class ProfileUnavailable(RuntimeError):
    """A call the host has no window for. Its message is the reason the row names."""


@value
class Kernel:
    """One kernel a window recorded: its name, its device time, its registers per thread and its occupancy proxy, the
    threads per block over the hardware cap, which is a static bound and not achieved occupancy. `threads` is every
    thread the launch started, `shared_bytes` the shared memory a block reserves and `wait_ns` the time between the
    launch's submit and its start on the device; each is None where the window does not read it."""

    duration_ns: int
    name: str
    occupancy_pct: float
    registers: int
    shared_bytes: int | None = None
    threads: int | None = None
    wait_ns: int | None = None


@value
class Window:
    """What one window recorded of a call. `gpu_ns` is the device time it saw, `wall_ns` the host time of the call
    with its completion, `kernels` the kernels it named (None where it names none), `bound` the profiler's verdict."""

    bound: str | None
    gpu_ns: int
    kernels: tuple[Kernel, ...] | None
    wall_ns: int


class Capture(ABC):
    """The window a host opens around one call. `window` runs the callee's call once inside it, saves the library's
    profile to `artifact` where the window has one, and returns what it recorded."""

    @abstractmethod
    def window(self, callee: Callee[None], artifact: Path | None) -> Window:
        """Run the call once inside the window and return what the window recorded."""


def launch_threads(grid: str, block: str) -> int | None:
    """Count launched threads only for a complete CUPTI grid and block."""
    if not all(re.fullmatch(r"[1-9]\d*x[1-9]\d*x[1-9]\d*", shape) for shape in (grid, block)):
        return None
    return math.prod(int(n) for shape in (grid, block) for n in shape.split("x"))


class MainboardCapture(Capture):
    """CUPTI through mainboard: every kernel of the call, whichever language launched it, with its registers and its
    threads per block."""

    @staticmethod
    def available() -> bool:
        return find_spec("mainboard") is not None

    def __init__(self, device_index: int) -> None:
        self._device_index = device_index
        try:
            from mainboard.profile import Profiler, ProfileReport
        except ImportError as error:
            raise ProfileUnavailable(MISSING_MAINBOARD) from error
        if find_spec("cupti") is None:
            raise ProfileUnavailable(MISSING_CUPTI)
        self._profiler, self._report = Profiler, ProfileReport

    def window(self, callee: Callee[None], artifact: Path | None) -> Window:
        _, profile = self._profiler.capture(lambda: callee.call(device=False), device_index=self._device_index)
        if artifact is not None:
            artifact.parent.mkdir(parents=True, exist_ok=True)
            profile.save(artifact)
        kernels = tuple(
            Kernel(
                duration_ns=kernel.duration_ns,
                name=kernel.name,
                occupancy_pct=kernel.occupancy_pct,
                registers=kernel.registers,
                shared_bytes=kernel.static_shared_mem + kernel.dynamic_shared_mem,
                threads=launch_threads(kernel.grid, kernel.block),
            )
            for kernel in profile.kernels
        )
        return Window(
            bound=self._report.from_profile(profile, iterations=1, peak_bandwidth_gbps=0.0).bound.value,
            gpu_ns=sum(kernel.duration_ns for kernel in kernels),
            kernels=kernels,
            wall_ns=profile.windows[0].wall_ns,
        )


class DeviceWindow(Capture):
    """The busy time of the device window that a callee times its call through, for a host that has no window of its own
    but whose device gives one, as krn's Metal host does. The window names no kernel, so its row keeps no kernel count,
    no bound and no launch shape. Its wall time is a plain call's host time, since the window's own setup would inflate
    the time of a timed call."""

    def window(self, callee: Callee[None], artifact: Path | None) -> Window:
        wall_ns = callee.call(device=False).host_ns
        busy_ns = callee.call(device=True).device_ns
        if busy_ns is None:
            raise ProfileUnavailable("the device window gave no busy time for the call")
        return Window(bound=None, gpu_ns=busy_ns, kernels=None, wall_ns=wall_ns)


@value
class ProfileFields:
    """The `profile_*` fields of a row: what one window recorded of the call, or why it recorded no kernel. Achieved
    rates divide the example's minimum traffic and operations by the window's device time, the sum of its kernels."""

    profile_achieved_gb_s: float | None = None
    profile_achieved_tflop_s: float | None = None
    profile_artifact: str | None = None
    profile_bound: str | None = None
    profile_gap: float | None = None
    profile_gpu_ms: float | None = None
    profile_kernels: int | None = None
    profile_occupancy: float | None = None
    profile_regs: int | None = None
    profile_shared_bytes: int | None = None
    profile_threads: int | None = None
    profile_top_kernel: str | None = None
    profile_top_ms: float | None = None
    profile_unavailable: str | None = None
    profile_wait_ms: float | None = None
    profile_wall_ms: float | None = None

    @classmethod
    def of(cls, window: Window, work: Cost) -> ProfileFields:
        """The fields of a window that recorded device time: the gap between device and wall time, the rates, and where
        the window names kernels, the longest one with its registers and occupancy."""
        if not window.gpu_ns:
            return cls(profile_kernels=None if window.kernels is None else 0, profile_unavailable=NO_ACTIVITY)
        timed = cls(
            profile_achieved_gb_s=work.bytes / window.gpu_ns,
            profile_achieved_tflop_s=work.flop / window.gpu_ns / 1e3,
            profile_gap=None if not window.wall_ns else 1 - window.gpu_ns / window.wall_ns,
            profile_gpu_ms=window.gpu_ns / NS_PER_MS,
            profile_wall_ms=window.wall_ns / NS_PER_MS,
        )
        if window.kernels is None:
            return replace(timed, profile_unavailable=BUSY_ONLY)
        top = max(window.kernels, key=lambda kernel: kernel.duration_ns)
        return replace(
            timed,
            profile_bound=window.bound,
            profile_kernels=len(window.kernels),
            profile_occupancy=top.occupancy_pct or None,
            profile_regs=top.registers or None,
            profile_shared_bytes=top.shared_bytes,
            profile_threads=top.threads,
            profile_top_kernel=top.name[:NAME_LIMIT],
            profile_top_ms=top.duration_ns / NS_PER_MS,
            profile_wait_ms=None if top.wait_ns is None else top.wait_ns / NS_PER_MS,
        )

    @classmethod
    def unavailable(cls, error: RuntimeError | ValueError) -> ProfileFields:
        """The fields of a call with no window: the reason of an unavailable call, else the error's type and message."""
        reason = str(error) if isinstance(error, ProfileUnavailable) else f"{type(error).__name__}: {error}"
        return cls(profile_unavailable=reason[:ERROR_LIMIT])
