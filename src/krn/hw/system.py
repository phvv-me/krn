"""Process-cached inventory; live readings remain explicit."""

import logging
from collections import Counter
from collections.abc import Callable
from dataclasses import fields, replace
from functools import cache, cached_property, partial
from importlib import import_module
from typing import TYPE_CHECKING

from patos import value_dispatch

from krn._internals.dataclass import value
from krn.facts.targets import Target
from krn.runtime.settings import current_settings

from ..errors import HardwareError, ProbeError
from .devices.base import Adapter, DeviceMemory, Probe, ReadingAdapter, Sensors, descriptor_match, same_adapter
from .enums import DeviceKind, Vendor
from .host import CPU, OS, Limits, Memory, PythonRuntime, Volume, psutil
from .insights import RULES, Insight
from .libraries import available_libraries
from .platforms import system_key
from .topology import Topology, detect_topology

if TYPE_CHECKING:
    from _typeshed import DataclassInstance

logger = logging.getLogger(__name__)

_RUNTIME_MASKS = {"HIP_VISIBLE_DEVICES": Vendor.AMD, "ZE_AFFINITY_MASK": Vendor.INTEL}


def _combined(primary: Callable[[], Sensors], fallback: Callable[[], Sensors]) -> Sensors:
    first, second = primary(), fallback()
    values = {
        f.name: getattr(first, f.name) if getattr(first, f.name) is not None else getattr(second, f.name)
        for f in fields(Sensors)
        if f.name != "sources"
    }
    sources = {
        name: first.sources.get(name, "") if getattr(first, name) is not None else second.sources.get(name, "")
        for name, value in values.items()
        if value is not None
    }
    return Sensors(**values, sources=sources)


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


def _first[T](primary: T | None, fallback: T | None) -> T | None:
    return primary if primary is not None else fallback


def _fill[T: DataclassInstance](primary: T, fallback: T) -> T:
    """A fact group with each unknown field taken from the fallback group."""
    return replace(
        primary, **{f.name: _first(getattr(primary, f.name), getattr(fallback, f.name)) for f in fields(primary)}
    )


def _merged(primary: ReadingAdapter, fallback: ReadingAdapter) -> ReadingAdapter:
    """The same physical adapter seen by two sources: primary readings, with unknown facts filled from the fallback."""
    return replace(
        primary,
        uuid=_first(primary.uuid, fallback.uuid),
        registry_id=_first(primary.registry_id, fallback.registry_id),
        integrated=_first(primary.integrated, fallback.integrated),
        pci_bus_id=_first(primary.pci_bus_id, fallback.pci_bus_id),
        product_id=_first(primary.product_id, fallback.product_id),
        driver=_first(primary.driver, fallback.driver),
        architecture=_first(primary.architecture, fallback.architecture),
        backend=_first(primary.backend, fallback.backend),
        description=_first(primary.description, fallback.description),
        boot_display=_first(primary.boot_display, fallback.boot_display),
        coherence_facts=_first(primary.coherence_facts, fallback.coherence_facts),
        memory_facts=_fill(primary.memory_facts, fallback.memory_facts),
        limit_facts=_fill(primary.limit_facts, fallback.limit_facts),
        pci=_fill(primary.pci, fallback.pci),
        telemetry_reader=partial(_combined, primary.telemetry, fallback.telemetry),
        process_reader=primary.processes if primary.process_reader else fallback.processes,
    )


def _absorb(known: list[ReadingAdapter], found: tuple[ReadingAdapter, ...]) -> tuple[list[ReadingAdapter], list[str]]:
    """Merge one provider's records into the adapters of earlier providers, in place.

    Physical evidence merges into the adapter it agrees with. A record without physical evidence merges only into the
    one earlier adapter it descriptor-matches, and only when no other record of its provider claims that adapter.
    A record whose descriptor ties several adapters is unattributed: it is neither merged nor aliased, and its probe
    failure names the ambiguity. A record that ties none is a new adapter.
    """
    earlier = tuple(known)
    claims = [tuple(i for i, d in enumerate(earlier) if descriptor_match(d, record)) for record in found]
    owners = Counter(i for indices in claims for i in indices)
    rejected, notes = [], []
    for record, candidates in zip(found, claims, strict=True):
        physical = next((i for i, d in enumerate(earlier) if same_adapter(d, record)), None)
        if physical is not None:
            known[physical] = _merged(known[physical], record)
        elif not candidates:
            known.append(record)
        elif len(candidates) == 1 and owners[candidates[0]] == 1:
            known[candidates[0]] = _merged(known[candidates[0]], record)
        else:
            rejected.append(record)
            count = len(candidates) if len(candidates) != 1 else owners[candidates[0]]
            notes.append(f"{record.source}: {record.name!r} matches {count} adapters; not merged")
    return rejected, notes


@value_dispatch(kind="system")
def discovery_order() -> tuple[Probe[ReadingAdapter], ...]:
    raise ProbeError(
        f"Unsupported system; known keys: {tuple(discovery_order.registry)}", "Use a supported operating system"
    )


def _probe(module: str, name: str) -> Probe[ReadingAdapter]:
    """An instance of `name` from `krn.hw.devices.<module>`, imported when its platform is detected, so a vendor
    package loads only on a system that probes for it."""
    return getattr(import_module(f".devices.{module}", __package__), name)()


@discovery_order.register("Darwin")
def _mac_probes() -> tuple[Probe[ReadingAdapter], ...]:
    return _probe("apple", "AppleProbe"), _probe("intel", "IntelProbe"), _probe("webgpu", "WGPUProbe")


@discovery_order.register("Linux")
def _linux_probes() -> tuple[Probe[ReadingAdapter], ...]:
    return (
        _probe("nv", "NVProbe"),
        _probe("amd", "AMDProbe"),
        _probe("intel", "IntelProbe"),
        _probe("sysman", "SysmanProbe"),
        _probe("generic", "DRMProbe"),
        _probe("webgpu", "WGPUProbe"),
    )


@value
class System:
    os: OS
    cpu: CPU
    memory: Memory
    volumes: tuple[Volume, ...]
    python: PythonRuntime
    limits: Limits
    adapters: tuple[Adapter, ...] = ()
    # Records whose descriptor ties several adapters of earlier providers: neither merged nor aliased.
    unattributed: tuple[Adapter, ...] = ()
    probe_failures: tuple[str, ...] = ()

    @cached_property
    def topology(self) -> Topology:
        return detect_topology(system=self.os.system)

    @cached_property
    def libraries(self) -> frozenset[str]:
        """Vendor kernel libraries available to adapters on this host."""
        return available_libraries(self.os.system)

    @classmethod
    @cache
    def detect(cls) -> System:
        limits = Limits.detect()
        cpu = CPU.detect()
        memory = Memory.detect(limits)
        adapters: list[ReadingAdapter] = []
        unattributed: list[ReadingAdapter] = []
        failures = []
        for probe in discovery_order(system=system_key()):
            try:
                status = probe.available()
                if not status:
                    failures.append(status.reason or f"{type(probe).__name__}: unavailable")
                    continue
                found = tuple(probe.discover())
            except (RuntimeError, OSError, ValueError, AttributeError) as error:
                failures.append(f"{type(probe).__name__}: {error}")
                logger.debug("Hardware source unavailable: %s", error)
                continue
            rejected, notes = _absorb(adapters, found)
            unattributed.extend(rejected)
            failures.extend(notes)
        return cls(
            os=OS.detect(),
            cpu=cpu,
            memory=memory,
            volumes=Volume.detect_all(),
            python=PythonRuntime.detect(),
            limits=limits,
            adapters=tuple(adapters),
            unattributed=tuple(unattributed),
            probe_failures=tuple(failures),
        )

    @cached_property
    def gpus(self) -> tuple[Adapter, ...]:
        return tuple(d for d in self.adapters if d.kind == DeviceKind.GPU)

    @cached_property
    def by_vendor(self) -> dict[Vendor, tuple[Adapter, ...]]:
        return {vendor: tuple(d for d in self.adapters if d.vendor == vendor) for vendor in Vendor}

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

    @cached_property
    def default_gpu(self) -> Adapter | None:
        """The runtime's default device: the visible GPU with the lowest runtime ordinal, then inventory order."""
        candidates = [d for d in self.visible_adapters if d.kind == DeviceKind.GPU and d.target is not None]
        ordered = sorted(candidates, key=lambda d: (d.ordinal is None, d.ordinal or 0))
        return ordered[0] if ordered else None

    @cached_property
    def targets(self) -> tuple[Target, ...]:
        return tuple(d.target for d in self.gpus if d.target is not None)

    @cached_property
    def total_device_memory(self) -> int | None:
        """Sum device budgets, or None when any budget is unknown; unified devices can overlap host memory."""
        totals = [d.memory.total for d in self.adapters]
        known = [total for total in totals if total is not None]
        return sum(known) if len(known) == len(totals) else None

    @property
    def target(self) -> Target:
        """Honor the explicit compiler override without changing the inventory."""
        if override := current_settings().run.target:
            return Target.of(override)
        if self.default_gpu is not None and self.default_gpu.target is not None:
            return self.default_gpu.target
        return self.cpu_target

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

    @cached_property
    def cpu_adapter(self) -> ReadingAdapter:
        """The host CPU as alias 0 of a device session; its architecture stays None when no compiler row fits it."""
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
            telemetry_reader=_host_telemetry,
        )

    def adapter(self, uuid: str) -> Adapter:
        matches = tuple(d for d in self.adapters if d.uuid == uuid)
        if len(matches) != 1:
            raise HardwareError(f"Adapter {uuid!r} has {len(matches)} matches", "Select a unique adapter UUID")
        return matches[0]

    def require(self, vendor: Vendor) -> tuple[Adapter, ...]:
        adapters = self.by_vendor[vendor]
        if not adapters:
            raise HardwareError(f"No {vendor.name} adapter detected", "Check the driver and device visibility masks")
        return adapters

    def insights(self) -> tuple[Insight, ...]:
        return tuple(insight for rule in RULES for insight in rule(self))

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
