import re
import socket
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from contextlib import suppress
from dataclasses import field, fields, replace
from enum import StrEnum, auto
from functools import cached_property
from math import isfinite
from types import MappingProxyType

from ..._internals.dataclass import Record, value
from ...errors import HardwareError
from ...facts.targets import Dtype, Feature, Intel, Target
from ..enums import DeviceKind, Evidence, MemoryModel, Vendor
from ..peaks import PeakRates, resolve

_BRANDS = (("apple", Vendor.APPLE), ("nvidia", Vendor.NV), ("amd", Vendor.AMD), ("intel", Vendor.INTEL))


def canonical_pci(address: str) -> str:
    """CUDA and NVML may pad the PCI domain to different widths."""
    parts = address.rsplit(":", 2)
    if len(parts) != 3:
        return address.lower()
    return f"{int(parts[0], 16):04x}:{parts[1].lower()}:{parts[2].lower()}"


def short_hostname() -> str:
    return socket.gethostname().split(".")[0]


def brand_vendor(text: str) -> Vendor:
    """Vendor named by a device or CPU string; UNKNOWN when no brand appears."""
    lowered = text.lower()
    return next((vendor for brand, vendor in _BRANDS if brand in lowered), Vendor.UNKNOWN)


def _name_head(name: str) -> str:
    """Product name without trademarks and suffixes such as '/PCIe/SSE2' or '(RPL-S)'."""
    return re.split(r"[/(]", re.sub(r"\((?:R|TM|C)\)", "", name, flags=re.IGNORECASE))[0].strip().lower()


@value
class DeviceMemory:
    """What the driver says about a device's memory; None is a fact it did not report."""

    total: int | None = None
    recommended_working_set: int | None = None
    max_buffer_length: int | None = None
    managed: bool | None = None
    concurrent_managed: bool | None = None
    system_access: bool | None = None
    host_page_tables: bool | None = None
    direct_managed_access_from_host: bool | None = None
    host_atomics: bool | None = None
    oversubscription: bool | None = None
    bus_width_bits: int | None = None
    clock_mhz: float | None = None
    ecc: bool | None = None

    def __post_init__(self) -> None:
        if self.total is not None and self.total < 0:
            raise ValueError("memory total must be non-negative")


class Allocation(StrEnum):
    """An allocation class: explicit device memory, migrating managed memory, or host memory read in place."""

    DEVICE = auto()
    MANAGED = auto()
    SYSTEM = auto()


_ALLOCATION_WAYS: Mapping[Allocation, tuple[str, str]] = MappingProxyType(
    {
        Allocation.DEVICE: ("device memory", "run on a device that owns the memory"),
        Allocation.MANAGED: ("managed memory", "allocate device memory and copy the data explicitly"),
        Allocation.SYSTEM: ("host memory read in place", "copy the host data into device memory first"),
    }
)


def allocation_instead(kind: Allocation) -> str:
    """The way out a class names when it is refused or cannot be confirmed."""
    return _ALLOCATION_WAYS[kind][1]


class ResidencyHint(StrEnum):
    """A performance hint on managed memory. A hint never changes a result, only where and when pages migrate."""

    PREFETCH = auto()
    READ_MOSTLY = auto()
    PREFERRED_LOCATION = auto()
    ACCESSED_BY = auto()


@value
class MemoryAccess:
    """What a device reaches, one probed capability at a time. Ownership is not here: the allocator owns its buffers."""

    explicit: bool
    managed: bool | None = None
    system: bool | None = None
    host_page_tables: bool | None = None
    direct_managed_access_from_host: bool | None = None
    coherent: bool | None = None
    concurrent: bool | None = None
    host_atomics: bool | None = None
    oversubscription: bool | None = None
    peer: bool | None = None

    def require(self, feature: str, target: str, instead: str, *facts: bool | None) -> None:
        """Raise unless every fact is True, naming the feature, the target, why it is missing and what to do instead."""
        if all(fact is True for fact in facts):
            return
        if not self.explicit:
            reason = "this process cannot see the device"
        elif False in facts:
            reason = "the hardware lacks it"
        else:
            reason = "the probe did not confirm it"
        raise HardwareError(f"{feature} is not available on {target}: {reason}", f"Instead: {instead}")

    def require_coherent(self, target: str) -> None:
        self.require(
            "coherent host and device access", target, "copy explicitly between host and device", self.coherent
        )

    def allocation_facts(self, kind: Allocation) -> tuple[bool | None, ...]:
        """The facts that admit an allocation class: the device's own memory needs explicit access, and each other class
        its own probe too. None is unprobed, which is not the same as False (the hardware lacks it)."""
        match kind:
            case Allocation.DEVICE:
                return (self.explicit,)
            case Allocation.MANAGED:
                return (self.explicit, self.managed)
            case Allocation.SYSTEM:
                return (self.explicit, self.system)

    def require_allocation(self, kind: Allocation, target: str) -> None:
        """Raise unless the device reaches the allocation class; each class names the facts it needs."""
        feature, instead = _ALLOCATION_WAYS[kind]
        self.require(feature, target, instead, *self.allocation_facts(kind))

    def require_system_atomics(self, target: str) -> None:
        self.require(
            "system-wide atomics",
            target,
            "keep the atomics on device memory and copy the results back",
            self.system,
            self.coherent,
            self.host_atomics,
        )

    def require_host_during_launch(self, target: str) -> None:
        """Managed memory is off limits to the host while a kernel runs, unless the device allows concurrent access."""
        if self.managed is not False:
            self.require(
                "host access to managed memory during a kernel",
                target,
                "wait for the kernel to complete before the host touches the memory",
                self.concurrent,
            )

    def require_residency_hint(self, hint: ResidencyHint, target: str) -> None:
        """Every residency hint names managed memory, so it needs managed memory confirmed on the device."""
        self.require(
            f"{str(hint).replace('_', ' ')} hint on managed memory",
            target,
            "drop the hint, since it changes speed and never results",
            self.managed,
        )


@value
class DeviceLimits:
    """The sizes a driver reports for one device; None is a size it did not report. `shared_memory_per_block` is what a
    kernel gets by default and `shared_memory_per_block_optin` what it gets by asking (NVIDIA's opt-in)."""

    compute_units: int | None = None
    subgroup_size: int | None = None
    subgroup_sizes: tuple[int, ...] | None = None
    max_threads_per_block: int | None = None
    max_grid: tuple[int, int, int] | None = None
    shared_memory_per_block: int | None = None
    shared_memory_per_block_optin: int | None = None
    shared_memory_per_multiprocessor: int | None = None
    max_threads_per_multiprocessor: int | None = None
    l2_bytes: int | None = None
    registers_per_block: int | None = None
    max_clock_mhz: float | None = None
    registers_per_multiprocessor: int | None = None
    max_blocks_per_multiprocessor: int | None = None
    constant_memory: int | None = None


@value
class PCILink:
    generation: int | None = None
    width: int | None = None
    numa_node: int | None = None
    cpu_affinity: tuple[int, ...] | None = None


@value
class NVLink:
    index: int
    active: bool
    version: tuple[int, int]


@value
class Sensors:
    """One device's raw sensor readings: a None field is one no reader gave, and `unavailable` names why where one said.
    The public face is `krn.devices.Telemetry`, which raises instead of returning None."""

    temperature_c: float | None = None
    slowdown_temperature_c: float | None = None
    fan_percent: float | None = None
    power_w: float | None = None
    power_limit_w: float | None = None
    clock_mhz: float | None = None
    max_clock_mhz: float | None = None
    utilization_percent: float | None = None
    memory_used_bytes: int | None = None
    memory_total_bytes: int | None = None
    memory_free_bytes: int | None = None
    memory_utilization_percent: float | None = None
    throttle_reasons: tuple[str, ...] | None = None
    performance_state: int | None = None
    fan_rpm: float | None = None
    energy_j: float | None = None
    clock_residency: tuple[tuple[float, float], ...] | None = None
    window_s: float | None = None
    slices: tuple[Sensors, ...] | None = None
    sources: Mapping[str, str] = field(default_factory=dict, hash=False)
    unavailable: Mapping[str, str] = field(default_factory=dict, hash=False)

    def __post_init__(self) -> None:
        self.__dict__["sources"] = MappingProxyType(dict(self.sources))
        self.__dict__["unavailable"] = MappingProxyType(dict(self.unavailable))

    def attributed(self, source: str) -> Sensors:
        return replace(
            self,
            sources={
                f.name: source
                for f in fields(self)
                if f.name not in ("sources", "unavailable") and getattr(self, f.name) is not None
            },
        )

    def updated(self, newer: Sensors) -> Sensors:
        """This reading with every field `newer` holds, each under the source and the reason `newer` gives."""
        held = {
            f.name: getattr(newer, f.name)
            for f in fields(newer)
            if f.name not in ("sources", "unavailable") and getattr(newer, f.name) is not None
        }
        return replace(
            self,
            **held,
            sources={**self.sources, **newer.sources},
            unavailable={**self.unavailable, **newer.unavailable},
        )


def positive(interval: float) -> float:
    """The interval of a sample, refused unless it is positive and finite."""
    if not isfinite(interval) or interval <= 0:
        raise ValueError("interval must be positive and finite")
    return interval


@value
class Process:
    pid: int
    name: str | None = None
    memory_bytes: int | None = None


class Adapter(Record, ABC):
    vendor: Vendor
    kind: DeviceKind = DeviceKind.GPU
    index: int
    """The probe's own enumeration number, not a session alias."""
    name: str
    uuid: str | None = None
    registry_id: int | None = None
    pci_bus_id: str | None = None
    architecture: str | None = None
    source: str
    backend: str | None = None
    description: str | None = None
    boot_display: bool | None = None
    memory_facts: DeviceMemory = DeviceMemory()
    limit_facts: DeviceLimits = DeviceLimits()
    capabilities: frozenset[str] = frozenset()
    pci: PCILink = PCILink()
    peak_facts: PeakRates = field(default_factory=PeakRates)
    coherence_facts: bool | None = None
    feature_facts: Mapping[Feature, bool] = field(default_factory=dict, hash=False)
    integrated: bool | None = None
    product_id: int | None = None
    driver: str | None = None
    visible: bool = True
    ordinal: int | None = None

    def __post_init__(self) -> None:
        if self.index < 0:
            raise ValueError("device index must be non-negative")
        if self.pci_bus_id is not None:
            self.__dict__["pci_bus_id"] = canonical_pci(self.pci_bus_id)
            bus = self.pci_bus_id.rsplit(":", 2)
            if self.integrated is None and len(bus) == 3 and bus[1] == "00":
                self.__dict__["integrated"] = True

    @cached_property
    def memory(self) -> DeviceMemory:
        return self.memory_facts

    @cached_property
    def limits(self) -> DeviceLimits:
        return self.limit_facts

    @cached_property
    def arch_key(self) -> str:
        """Stable dot-free compiler architecture, or normalized probe identity."""
        target = self.target
        return (target.arch if target is not None else self.architecture or "unknown").lower().replace(".", "_")

    @cached_property
    def coherent(self) -> bool | None:
        """Whether host memory is a cache-coherent peer. Unknown is not false, but a discrete card is not coherent."""
        if self.coherence_facts is not None:
            return self.coherence_facts
        if self.integrated is False:
            return False
        return None

    @cached_property
    def memory_model(self) -> MemoryModel:
        """How this device's memory relates to the host's, from what its driver reports.

        The host CPU and a software renderer on it are HOST. An integrated device that its driver reports coherent
        with the host (Metal's hasUnifiedMemory), or that reads pageable host memory through the host's own page
        tables, is UNIFIED (NVIDIA GB10 read it at 86% of its own memory's bandwidth). A card with its own memory that
        reads host pages coherently through those tables is COHERENT (GH200). Anything else is DISCRETE, which copies
        and is correct everywhere: a card that reaches pageable memory over the bus (Linux HMM) is one, since an RTX
        4090 read it at 10 GB/s against 900 from its own memory."""
        memory = self.memory
        if self.kind in {DeviceKind.CPU, DeviceKind.SOFTWARE}:
            return MemoryModel.HOST
        if self.integrated is True and (
            self.coherent is True or (memory.system_access is True and memory.host_page_tables is True)
        ):
            return MemoryModel.UNIFIED
        if self.integrated is False and memory.host_page_tables is True and self.coherent is True:
            return MemoryModel.COHERENT
        return MemoryModel.DISCRETE

    @cached_property
    def shares_host(self) -> bool:
        """Whether this device's kernels read host arrays in place at about the speed of its own allocations."""
        return self.memory_model.shares_host

    @cached_property
    def access(self) -> MemoryAccess:
        """What this device reaches, each capability probed on its own; an unprobed one stays None."""
        return MemoryAccess(
            explicit=self.visible,
            managed=self.memory.managed,
            system=self.memory.system_access,
            host_page_tables=self.memory.host_page_tables,
            direct_managed_access_from_host=self.memory.direct_managed_access_from_host,
            coherent=self.coherent,
            concurrent=self.memory.concurrent_managed,
            host_atomics=self.memory.host_atomics,
            oversubscription=self.memory.oversubscription,
        )

    @cached_property
    def peak(self) -> PeakRates:
        return resolve(self.arch_key, self.name, self.limits.compute_units, self.limits.max_clock_mhz, self.peak_facts)

    @cached_property
    def published_features(self) -> frozenset[str]:
        """What the published target row lists for this architecture; empty when no row matches."""
        target = self.target
        if target is None:
            return frozenset()
        features: set[str] = {feature.value.replace("_", "-") for feature in target.features}
        if Feature.TENSOR_CORE in target.features:
            features.add("tensor-cores")
        names = {Dtype.F16: "fp16", Dtype.BF16: "bf16", Dtype.I8: "int8"}
        features.update(names[dtype] for dtype in target.storage if dtype in names)
        if any(dtype.value.startswith("f8") for dtype in target.storage):
            features.add("fp8")
        return frozenset(features)

    @cached_property
    def features(self) -> frozenset[str]:
        """Published features plus the driver-reported `capabilities`, which stay separate on the adapter."""
        return self.capabilities | self.published_features

    @cached_property
    def link(self) -> PCILink:
        return self.pci

    @cached_property
    def token(self) -> str:
        """`vendor/kind/evidence/key`, from the strongest physical evidence the probe carries. Only physical evidence
        names one card across discoveries: a descriptor token labels one probe's record and never merges."""
        if self.uuid is not None:
            evidence, key = Evidence.UUID, self.uuid
        elif self.pci_bus_id is not None:
            evidence, key = Evidence.PCI, self.pci_bus_id
        elif self.registry_id is not None:
            evidence, key = Evidence.REGISTRY, str(self.registry_id)
        elif self.kind == DeviceKind.CPU and self.source == "host":
            evidence, key = Evidence.HOST, short_hostname()
        else:
            evidence, key = Evidence.DESCRIPTOR, f"{self.source}:{self.index}:{self.name}"
        return f"{self.vendor.name.lower()}/{self.kind}/{evidence}/{key}"

    @cached_property
    def row(self) -> Target | None:
        """The hand-written row the architecture names; an Intel GPU whose architecture names none, by PCI product."""
        if self.architecture is not None:
            with suppress(ValueError, KeyError):
                return Target.of(self.architecture)
        if self.vendor == Vendor.INTEL and self.product_id is not None:
            return Intel.of_pci(self.product_id)
        return None

    @cached_property
    def target(self) -> Target | None:
        """What this device's kernels compile for: its row, corrected by the driver's features, opt-in shared bytes
        and warp size."""
        if self.row is None:
            return None
        limits = self.limits
        return self.row.refined(
            self.feature_facts, shared_bytes=limits.shared_memory_per_block_optin, warp_size=limits.subgroup_size
        )

    @abstractmethod
    def telemetry(self) -> Sensors: ...

    @abstractmethod
    def processes(self) -> tuple[Process, ...] | None: ...

    @abstractmethod
    def nvlinks(self) -> tuple[NVLink, ...] | None: ...

    def during(self, work: Callable[[], None], every: float | None = None) -> Sensors:
        """Read telemetry over one run of `work`."""
        work()
        return self.telemetry()

    def sample(self, *, interval: float) -> Sensors:
        """Read telemetry; rate-based sources override this with two timed samples."""
        positive(interval)
        return self.telemetry()

    def snapshot(self) -> Sensors:
        """One telemetry call without waiting; independently queried sensors are not atomic."""
        return self.telemetry()


def _shared_identity(first: Adapter, second: Adapter) -> list[bool]:
    """For each physical identity both records carry (UUID, PCI bus id, registry id): whether they agree."""
    pairs = [(getattr(first, name), getattr(second, name)) for name in ("uuid", "pci_bus_id", "registry_id")]
    return [left == right for left, right in pairs if left is not None and right is not None]


def same_adapter(first: Adapter, second: Adapter) -> bool:
    """Whether two probe records describe one physical adapter: physical evidence agrees and nothing contradicts it."""
    if (first.vendor, first.kind) != (second.vendor, second.kind):
        return False
    agreements = _shared_identity(first, second)
    return bool(agreements) and all(agreements)


def descriptor_match(first: Adapter, second: Adapter) -> bool:
    """A candidate test only: vendor, kind and product id (else name head) agree, and no physical identity
    contradicts."""
    if (first.vendor, first.kind) != (second.vendor, second.kind) or not all(_shared_identity(first, second)):
        return False
    if first.product_id is not None and second.product_id is not None:
        return first.product_id == second.product_id
    return _name_head(first.name) == _name_head(second.name)


class ReadingAdapter(Adapter):
    telemetry_reader: Callable[[], Sensors] = field(default=Sensors, repr=False, compare=False)
    process_reader: Callable[[], tuple[Process, ...] | None] | None = field(default=None, repr=False, compare=False)
    nvlink_reader: Callable[[], tuple[NVLink, ...] | None] | None = field(default=None, repr=False, compare=False)

    def telemetry(self) -> Sensors:
        return self.telemetry_reader()

    def processes(self) -> tuple[Process, ...] | None:
        return self.process_reader() if self.process_reader is not None else None

    def nvlinks(self) -> tuple[NVLink, ...] | None:
        return self.nvlink_reader() if self.nvlink_reader is not None else None


@value
class Availability:
    available: bool
    reason: str | None = None

    def __bool__(self) -> bool:
        return self.available


def availability[T](source: str, read: Callable[[], T]) -> Availability:
    try:
        result = read()
        return Availability(available=bool(result), reason=None if result else f"{source}: no devices")
    except (RuntimeError, OSError, ValueError, AttributeError) as error:
        return Availability(available=False, reason=f"{source}: {error}")


class Probe[A: Adapter](ABC):
    @abstractmethod
    def available(self) -> Availability: ...

    @abstractmethod
    def discover(self) -> tuple[A, ...]: ...
