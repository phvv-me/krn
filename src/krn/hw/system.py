from dataclasses import field
from functools import cached_property

from .._internals.dataclass import value
from ..errors import HardwareError
from ..facts.targets import Target
from ..runtime.settings import current_settings
from .devices.base import Adapter, DeviceLimits, DeviceMemory, ReadingAdapter, Sensors
from .devices.capabilities import Capabilities
from .devices.discovery import found
from .enums import DeviceKind, Vendor
from .host import CPU, OS, Limits, Memory, PythonRuntime, Volume, psutil
from .insights import RULES, Insight
from .libraries import available_libraries
from .topology import Topology, detect_topology

_RUNTIME_MASKS = {"HIP_VISIBLE_DEVICES": Vendor.AMD, "ZE_AFFINITY_MASK": Vendor.INTEL}


def _host_telemetry(interval: float | None = None) -> Sensors:
    """The host's memory now and its CPU load, attributed to psutil: the load since the last call, or over `interval`
    seconds. Without psutil nothing is claimed."""
    if psutil is None:
        return Sensors()
    memory = psutil.virtual_memory()
    return Sensors(
        memory_total_bytes=memory.total,
        memory_used_bytes=memory.used,
        memory_free_bytes=memory.available,
        utilization_percent=psutil.cpu_percent(interval=interval),
    ).attributed("psutil")


class _HostCPU(ReadingAdapter):
    """The host CPU, whose load is a rate: a sample times it over the interval, which a snapshot cannot do."""

    def sample(self, *, interval: float) -> Sensors:
        super().sample(interval=interval)
        return _host_telemetry(interval)


@value
class System:
    """This machine, found when constructed: `System()` probes the host and every device once a process, and builds
    each device's capabilities, read as `system.devices[i].features`, `.model`, `.limits` and so on."""

    os: OS = field(default_factory=lambda: found().os)
    cpu: CPU = field(default_factory=lambda: found().cpu)
    limits: Limits = field(default_factory=lambda: found().limits)
    memory: Memory = field(default_factory=lambda: found().memory)
    volumes: tuple[Volume, ...] = field(default_factory=lambda: found().volumes)
    python: PythonRuntime = field(default_factory=lambda: found().python)
    adapters: tuple[Adapter, ...] = field(default_factory=lambda: found().adapters)
    unattributed: tuple[Adapter, ...] = field(default_factory=lambda: found().unattributed)
    probe_failures: tuple[str, ...] = field(default_factory=lambda: found().failures)

    @cached_property
    def by_vendor(self) -> dict[Vendor, tuple[Adapter, ...]]:
        return {vendor: tuple(d for d in self.adapters if d.vendor == vendor) for vendor in Vendor}

    @cached_property
    def cpu_adapter(self) -> ReadingAdapter:
        """The host CPU as alias 0 of a device session; its architecture stays None when no compiler row fits it. Its
        compute units are the CPUs this process may use, its affinity within its cgroup's quota."""
        try:
            architecture = self.cpu_target.arch
        except HardwareError:
            architecture = None
        return _HostCPU(
            vendor=self.cpu.vendor,
            kind=DeviceKind.CPU,
            index=0,
            name=self.cpu.name,
            source="host",
            backend="cpu",
            architecture=architecture,
            memory_facts=DeviceMemory(total=self.memory.total),
            capabilities=self.cpu.features,
            limit_facts=DeviceLimits(compute_units=max(1, int(self.limits.usable_cpus))),
            telemetry_reader=_host_telemetry,
        )

    @cached_property
    def default_gpu(self) -> Adapter | None:
        """The runtime's default device: the visible GPU with the lowest runtime ordinal, then inventory order."""
        candidates = [d for d in self.visible_adapters if d.kind == DeviceKind.GPU and d.target is not None]
        ordered = sorted(candidates, key=lambda d: (d.ordinal is None, d.ordinal or 0))
        return ordered[0] if ordered else None

    @cached_property
    def devices(self) -> tuple[Capabilities, ...]:
        """The capabilities of every device this process sees: the host CPU first, then each GPU and NPU."""
        return tuple(Capabilities(adapter=adapter) for adapter in (self.cpu_adapter, *self.visible_adapters))

    @cached_property
    def gpus(self) -> tuple[Adapter, ...]:
        return tuple(d for d in self.adapters if d.kind == DeviceKind.GPU)

    @cached_property
    def libraries(self) -> frozenset[str]:
        """Vendor kernel libraries available to adapters on this host."""
        return available_libraries(self.os.system)

    @cached_property
    def targets(self) -> tuple[Target, ...]:
        return tuple(d.target for d in self.gpus if d.target is not None)

    @cached_property
    def topology(self) -> Topology:
        return detect_topology(system=self.os.system)

    @cached_property
    def total_device_memory(self) -> int | None:
        """Sum device budgets, or None when any budget is unknown; unified devices can overlap host memory."""
        totals = [d.memory.total for d in self.adapters]
        known = [total for total in totals if total is not None]
        return sum(known) if len(known) == len(totals) else None

    @cached_property
    def visible_adapters(self) -> tuple[Adapter, ...]:
        """Adapters the probes expose; CUDA visibility is already in the probe, so only the other masks apply here."""
        result = tuple(d for d in self.adapters if d.visible)
        for key, mask in self.limits.masks:
            if key not in _RUNTIME_MASKS:
                continue
            vendor = _RUNTIME_MASKS[key]
            tokens = mask.split(",")
            if vendor == Vendor.INTEL:
                tokens = [token.partition(".")[0] for token in tokens]
            result = tuple(
                d
                for d in result
                if d.vendor != vendor
                or str(d.index) in tokens
                or (d.uuid is not None and any(d.uuid.startswith(token) for token in tokens if token))
            )
        return result

    @property
    def cpu_target(self) -> Target:
        """The host CPU's compiler row: the widest x86 row its flags allow, or NEON on arm64."""
        if self.cpu.architecture in {"arm64", "aarch64"}:
            return Target.of("neon")
        if self.cpu.architecture not in {"x86_64", "AMD64"}:
            raise HardwareError(
                f"No supported compiler target for {self.cpu.architecture}",
                f"The CPU backend builds x86_64 and arm64 hosts only, so this {self.cpu.architecture} host has no CPU "
                "target to run on; install a GPU backend extra such as krn[apple] or krn[nvidia]",
            )
        features = self.cpu.features
        return Target.of("spr" if "amx_tile" in features else "avx512" if "avx512f" in features else "avx2")

    @property
    def target(self) -> Target:
        """Honor the explicit compiler override without changing the inventory."""
        if override := current_settings().run.target:
            return Target.of(override)
        if self.default_gpu is not None and self.default_gpu.target is not None:
            return self.default_gpu.target
        return self.cpu_target

    @staticmethod
    def forget() -> None:
        """Drop what the last `System()` found, so the next one probes the machine again."""
        found.cache_clear()

    def __post_init__(self) -> None:
        _ = self.devices

    def adapter(self, uuid: str) -> Adapter:
        matches = tuple(d for d in self.adapters if d.uuid == uuid)
        if len(matches) != 1:
            raise HardwareError(f"Adapter {uuid!r} has {len(matches)} matches", "Select a unique adapter UUID")
        return matches[0]

    def describe(self) -> str:
        lines = [
            f"{self.os.distribution} {self.os.distribution_version} ({self.os.architecture})",
            f"CPU: {self.cpu.name}; {self.cpu.logical_cores} logical cores; {self.limits.usable_cpus:g} usable",
            f"Memory: {self.memory.total} bytes; page size {self.memory.page_size}",
            f"Python: {self.python.version} {self.python.implementation}; GIL {self.python.gil_enabled}",
        ]
        lines.extend(
            f"GPU {d.vendor.name}:{d.index}: {d.name}; {d.architecture or 'unknown architecture'}; "
            f"{d.memory.total} bytes"
            for d in self.gpus
        )
        lines.extend(f"Volume {v.path}: {v.free}/{v.total} bytes free" for v in self.volumes)
        return "\n".join(lines)

    def insights(self) -> tuple[Insight, ...]:
        return tuple(insight for rule in RULES for insight in rule(self))

    def require(self, vendor: Vendor) -> tuple[Adapter, ...]:
        adapters = self.by_vendor[vendor]
        if not adapters:
            raise HardwareError(f"No {vendor.name} adapter detected", "Check the driver and device visibility masks")
        return adapters

    def table(self) -> str:
        """Every device's capability table, one after another."""
        return "\n\n".join(device.table() for device in self.devices)
