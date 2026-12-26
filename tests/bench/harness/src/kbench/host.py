"""The host a run measures on: the machine facts its rows name, the device timer its languages share and the thermal
guard its samples wait on. `default()` is the host of this process: the one a package registers under the `kbench.hosts`
entry point group, which krn does to time on its device, and otherwise the generic host, which finds a CUDA card through
torch, a Metal GPU through PyObjC or the CPU."""

import os
import platform
import re
import subprocess
import tomllib
from abc import ABC, abstractmethod
from collections.abc import Callable
from functools import cache, cached_property
from importlib.metadata import entry_points
from pathlib import Path

from ._values import value
from .callee import Callee, Guard, Synchronized
from .capacity import CPUAllocation, shared_memory_budget
from .capacity import host_memory_budget as host_memory_budget
from .foreign import Run
from .host_julia import JuliaRun
from .host_mojo import MojoRun
from .languages import Clock, get
from .light import Peak
from .memory import DeviceMemory, MetalMemory, NvidiaMemory
from .placement import UNKNOWN, Probe, RanOn
from .profile import DeviceWindow, MainboardCapture, ProfileUnavailable, Window
from .timers import CPUTimer, CUDATimer, MetalTimer, Timer

try:
    import torch
except ImportError:
    torch = None

try:
    import mlx.core as mx
except ImportError:
    mx = None

try:
    import Metal
except ImportError:
    Metal = None

HOSTS = "kbench.hosts"
MACHINES = Path(__file__).with_name("machines.toml")
NV = "nv"
FOREIGN: dict[str, type[Run]] = {".jl": JuliaRun, ".mojo": MojoRun}
GPU_NAMES = {NV: "NVIDIA GPU", "apple": "Apple GPU", "amd": "AMD GPU", "intel": "Intel GPU"}


@cache
def machine_aliases() -> dict[str, str]:
    """The short name of each device, from the alias map beside this module."""
    return tomllib.loads(MACHINES.read_text())["machines"]


@value
class Machine:
    """The machine a run measured on: its device's name, vendor, architecture and kind, its CPU and GPU names, and the
    memory the size rule budgets against. `gpu` is None on a machine with no GPU. `hardware_id` is the identity token of
    the card that ran the work, so a result names its physical device; UNKNOWN ("unknown") when the host cannot name
    one, which is stated, never left empty. `driver` is the version of the device's driver, None where the host reads
    none."""

    arch: str
    cpu: str
    gpu: str | None
    index: int | None
    kind: str
    memory_bytes: int
    name: str
    vendor: str
    hardware_id: str
    cpu_allocation: CPUAllocation | None = None
    driver: str | None = None

    def same_placement(self, other: Machine) -> bool:
        """Whether two probes in this process identify the same execution device."""
        if self.kind != other.kind:
            return False
        if self.kind == RanOn.CPU:
            return True
        if UNKNOWN not in (self.hardware_id, other.hardware_id):
            return self.hardware_id == other.hardware_id
        return self.index is not None and (self.vendor, self.index) == (other.vendor, other.index)

    @property
    def short_name(self) -> str:
        """The machine's name in a file name: its alias in the report's map, else its device name, sanitized."""
        return machine_aliases().get(self.name) or re.sub(r"[^a-z0-9]+", "-", self.name.lower()).strip("-")

    def device(self, ran_on: RanOn) -> str:
        """The name of the device a call placed `ran_on` ran on: the machine's CPU or GPU, `unknown` otherwise."""
        match ran_on:
            case RanOn.CPU:
                return self.cpu
            case RanOn.GPU if self.gpu is not None:
                return self.gpu
        return UNKNOWN


UNKNOWN_MACHINE = Machine(
    arch=UNKNOWN,
    cpu=UNKNOWN,
    gpu=None,
    index=None,
    kind=UNKNOWN,
    memory_bytes=0,
    name=UNKNOWN,
    vendor=UNKNOWN,
    hardware_id=UNKNOWN,
)


class Host(ABC):
    """The machine of a run and how its calls are timed. `timer` synchronizes the device around every call of its
    languages, and `guard` is a fresh thermal guard for each callee, or None where the host reads no device
    telemetry."""

    @property
    @abstractmethod
    def machine(self) -> Machine:
        """The facts of the machine that every row names."""

    @property
    @abstractmethod
    def timer(self) -> Timer:
        """The device timer of this host: the synchronize around each call and the flush before each sample."""

    @property
    def peak(self) -> Peak | None:
        """The speed of light of this host's device (`kbench.light`), None where the host knows none: its rows carry no
        share."""
        return None

    @property
    def default_ran_on(self) -> RanOn:
        """Where a call of this host runs when its driver does not report it: the kind of the host's device."""
        return RanOn.of_kind(self.machine.kind)

    @property
    def guard(self) -> Guard | None:
        return None

    @cached_property
    def torch_synchronize(self) -> Callable[[], None]:
        """The wait for torch's work, chosen once, so no sample pays for the choice.

        On CUDA it is the timer's context synchronize, which waits for torch's work on the primary context too and is
        the call every CUDA language makes; on MPS it is torch's own, since torch's queue is not the timer's."""
        if torch is None:
            raise RuntimeError("torch is not installed, so its synchronize is unknown")
        if self.machine.kind == RanOn.CPU:
            return self.timer.synchronize
        return torch.mps.synchronize if torch.backends.mps.is_available() else self.timer.synchronize

    @cached_property
    def mlx_synchronize(self) -> Callable[[], None]:
        """The wait for MLX's work: its own stream, which the device timer does not see, as torch's MPS queue."""
        if mx is None:
            raise RuntimeError("MLX is not installed, so its synchronize is unknown")
        return mx.synchronize

    @cached_property
    def memory(self) -> DeviceMemory | None:
        """The reader of this host's GPU memory: NVML on NVIDIA, the default Metal device on Apple, None on a CPU."""
        machine = self.machine
        if machine.gpu is None:
            return None
        if machine.vendor == NV and machine.index is not None:
            return NvidiaMemory(machine.index)
        return MetalMemory() if machine.vendor == "apple" else None

    @cached_property
    def cpu(self) -> CPUTimer:
        """The host clock of a NumPy call, flushed by a read of a large array."""
        return CPUTimer()

    def callee(self, language: str, timed: Callable[[], None]) -> Callee[None]:
        """The callee that times `timed` for `language` on this host: the host clock around the device timer's
        synchronize, or around the CPU clock for a NumPy call."""
        match get(language).clock:
            case Clock.CPU:
                return Synchronized(timed, self.cpu, guard=self.guard)
            case Clock.DEVICE:
                return Synchronized(timed, self.timer, guard=self.guard)
            case Clock.TORCH:
                return Synchronized(timed, self.timer, synchronize=self.torch_synchronize, guard=self.guard)
            case Clock.MLX:
                return Synchronized(timed, self.timer, synchronize=self.mlx_synchronize, guard=self.guard)
            case Clock.KRN:
                raise RuntimeError(f"{language!r} needs krn's host, whose device timer synchronizes its launches")
            case Clock.CHILD:
                raise RuntimeError(f"{language!r} is timed by its child process, which its host's run opens")

    def synchronizer(self, language: str) -> Callable[[], None]:
        """The call that returns once the work `language` queued on this host has finished."""
        match get(language).clock:
            case Clock.CPU:
                return self.cpu.synchronize
            case Clock.TORCH:
                return self.torch_synchronize
            case Clock.MLX:
                return self.mlx_synchronize
            case _:
                return self.timer.synchronize

    def probe(self, language: str) -> Probe:
        """The probe that reads where a call of `language` ran on this host."""
        return get(language).probe

    def profile(self, language: str, callee: Callee[None], artifact: Path | None) -> Window:
        """One window around a call of `language` after its timing: CUPTI on NVIDIA, else the window the callee's device
        times its call through, else `ProfileUnavailable` with the reason. A child process's calls are not in this
        process, so no window here sees them."""
        if get(language).clock is Clock.CHILD:
            raise ProfileUnavailable("child process: profile through the driver")
        if self.machine.vendor == NV and MainboardCapture.available():
            if self.machine.index is None:
                raise ProfileUnavailable("missing CUDA device index")
            return MainboardCapture(self.machine.index).window(callee, artifact)
        if callee.device_timed:
            return DeviceWindow().window(callee, artifact)
        raise ProfileUnavailable(f"no {GPU_NAMES.get(self.machine.vendor, 'GPU')} activity API for {language}")


class GenericHost(Host):
    """The host kbench finds without krn: a CUDA card through torch, a Metal GPU through PyObjC, or else the CPU. Its
    timer is that accelerator's, and it has no thermal guard, since the guard reads telemetry only krn reads."""

    @cached_property
    def machine(self) -> Machine:
        cpu = local_cpu_name()
        if torch is not None and torch.cuda.is_available():
            index = torch.cuda.current_device()
            major, minor = torch.cuda.get_device_capability(index)
            name = torch.cuda.get_device_name(index)
            card = torch.cuda.get_device_properties(index)
            return Machine(
                arch=f"sm_{major}{minor}",
                cpu=cpu,
                gpu=gpu_name("nv", name),
                index=index,
                kind="gpu",
                memory_bytes=shared_memory_budget() if card.is_integrated else card.total_memory,
                name=name,
                vendor="nv",
                hardware_id=UNKNOWN,
            )
        if (name := _metal_name()) is not None:
            return Machine(
                arch=platform.machine(),
                cpu=cpu,
                gpu=gpu_name("apple", name),
                index=0,
                kind="gpu",
                memory_bytes=shared_memory_budget(),
                name=name,
                vendor="apple",
                hardware_id=UNKNOWN,
            )
        return Machine(
            arch=platform.machine(),
            cpu=cpu,
            gpu=None,
            index=None,
            kind="cpu",
            memory_bytes=shared_memory_budget(),
            name=platform.processor() or platform.machine(),
            vendor="unknown",
            hardware_id=UNKNOWN,
        )

    @cached_property
    def timer(self) -> Timer:
        if torch is not None and torch.cuda.is_available():
            return CUDATimer(torch.cuda.current_device())
        if _metal_name() is not None:
            return MetalTimer()
        return self.cpu


def bound_device_memory() -> None:
    """Have torch refuse memory past `shared_memory_budget` on a GPU that takes it from the host.

    Triton's and Helion's versions allocate through torch too. Once such a GPU holds the machine's memory, the kernel
    kills what it finds: torch's masked attention over 1,000,000 tokens took 84 of Thor's 122 GB, three sessions in a
    row, and the third took the machine down (2026-12-23).
    """
    if torch is None or not torch.cuda.is_available():
        return
    card = torch.cuda.get_device_properties(torch.cuda.current_device())
    if card.is_integrated:
        torch.cuda.set_per_process_memory_fraction(min(1.0, shared_memory_budget() / card.total_memory))


def cpu_name(model: str, cores: int) -> str:
    """The name of a CPU in a record: its model and core count, as `Apple M4 Pro CPU, 12 cores`."""
    return f"{model} CPU, {cores} cores"


def gpu_name(vendor: str, name: str) -> str:
    """The name of a GPU in a record. Apple's GPU is part of its chip, so its name says that it is the GPU."""
    return f"{name} GPU" if vendor == "apple" else name


def _metal_name() -> str | None:
    """The name of the system's default Metal GPU, None where PyObjC Metal or a Metal device is missing."""
    if Metal is None or (device := Metal.MTLCreateSystemDefaultDevice()) is None:
        return None
    return str(device.name())


@cache
def local_cpu_name() -> str:
    """One OS-derived CPU label across environments, independent of optional architecture packages."""
    return cpu_name(_cpu_model(), os.cpu_count() or 1)


def _cpu_model() -> str:
    """The OS model name, or the implementer and part of each type of Arm core."""
    if platform.system() == "Darwin":
        brand = ["sysctl", "-n", "machdep.cpu.brand_string"]
        return subprocess.run(brand, capture_output=True, text=True, check=True).stdout.strip()
    parts = set()
    cpuinfo = Path("/proc/cpuinfo")
    for block in (cpuinfo.read_text() if cpuinfo.is_file() else "").split("\n\n"):
        fields = dict(line.split(":", 1) for line in block.splitlines() if ":" in line)
        fields = {key.strip(): value.strip() for key, value in fields.items()}
        if model := fields.get("model name"):
            return model
        if "CPU implementer" in fields and "CPU part" in fields:
            parts.add(f"{fields['CPU implementer']}/{fields['CPU part']}")
    if parts:
        return f"Arm {', '.join(sorted(parts))}"
    return platform.processor() or platform.machine()


_PROVIDED: list[Callable[[], Host]] = []


@cache
def default() -> Host:
    """The host of this process: the factory registered under `kbench.hosts` or provided, else the generic host.

    Two factories at once are refused, since one run times on one host."""
    factories = {*(entry.load() for entry in entry_points(group=HOSTS)), *_PROVIDED}
    if len(factories) > 1:
        raise RuntimeError(f"more than one host is registered under {HOSTS!r}; a run times on exactly one")
    return factories.pop()() if factories else GenericHost()


def provide(factory: Callable[[], Host]) -> None:
    """Time this process on the host of `factory`, before the first call of `default`.

    A conftest that imports its package from a tree calls it, since only an installed package has entry points."""
    _PROVIDED.append(factory)
