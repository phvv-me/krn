from collections.abc import Callable, Mapping
from contextlib import suppress
from dataclasses import field
from functools import cached_property
from socket import gethostname

from ..._internals.dataclass import Record, value
from ...facts.targets import Feature, Target
from ..enums import DeviceKind, MemoryModel, Vendor
from ..peaks import PeakRates, resolve


def canonical_pci(address: str) -> str:
    """A PCI address with its domain in four digits, which drivers pad to different widths."""
    domain, bus, slot = address.lower().rsplit(":", 2)
    return f"{int(domain, 16):04x}:{bus}:{slot}"


def short_hostname() -> str:
    return gethostname().split(".")[0]


@value
class DeviceMemory:
    """What the driver says about a device's memory; None is a fact it did not report.

    reads_host: whether kernels read pageable host memory. host_page_tables: whether they do so through the host's own
    page tables. coherent: whether host memory is a cache-coherent peer."""

    total: int | None = None
    max_buffer_length: int | None = None
    reads_host: bool | None = None
    host_page_tables: bool | None = None
    coherent: bool = False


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
    max_threads_per_multiprocessor: int | None = None
    registers_per_block: int | None = None
    registers_per_multiprocessor: int | None = None
    max_clock_mhz: float | None = None


@value
class Reading:
    """What a device's sensors say of one run of work; None is a sensor it does not have.

    clock_mhz: the mean clock over the time the device was on, or the clock at the end where it counts no time.
    clock_residency: (clock in MHz, share of the time) for each clock it ran at; the clock 0 is powered off.
    energy_j: the energy it used. window_s: the time between the two readings of its counters."""

    clock_mhz: float | None = None
    clock_residency: tuple[tuple[float, float], ...] | None = None
    energy_j: float | None = None
    window_s: float | None = None


class Adapter(Record):
    """One device as its runtime reports it, which a device session gives an alias and a launching `Device`."""

    vendor: Vendor
    kind: DeviceKind = DeviceKind.GPU
    name: str
    source: str
    architecture: str | None = None
    driver: str | None = None
    ordinal: int | None = None
    uuid: str | None = None
    pci_bus_id: str | None = None
    registry_id: int | None = None
    integrated: bool | None = None
    memory: DeviceMemory = DeviceMemory()
    limits: DeviceLimits = DeviceLimits()
    peak_facts: PeakRates = field(default_factory=PeakRates)
    feature_facts: Mapping[Feature, bool] = field(default_factory=dict, hash=False)

    @cached_property
    def memory_model(self) -> MemoryModel:
        """How this device's memory relates to the host's, from what its driver reports.

        An integrated device that its driver reports coherent with the host (Metal's hasUnifiedMemory), or that reads
        pageable host memory through the host's own page tables, is UNIFIED (NVIDIA GB10 read it at 86% of its own
        memory's bandwidth). A card with its own memory that reads host pages coherently through those tables is
        COHERENT (GH200). Anything else is DISCRETE, which copies and is correct everywhere: a card that reaches
        pageable memory over the bus (Linux HMM) is one, since an RTX 4090 read it at 10 GB/s against 900 from its own
        memory."""
        memory = self.memory
        if self.kind is DeviceKind.CPU:
            return MemoryModel.HOST
        if self.integrated and (memory.coherent or (memory.reads_host and memory.host_page_tables)):
            return MemoryModel.UNIFIED
        if self.integrated is False and memory.host_page_tables and memory.coherent:
            return MemoryModel.COHERENT
        return MemoryModel.DISCRETE

    @cached_property
    def shares_host(self) -> bool:
        """Whether this device's kernels read host arrays in place at about the speed of its own allocations."""
        return self.memory_model.shares_host

    @cached_property
    def peak(self) -> PeakRates:
        arch = self.target.arch if self.target is not None else ""
        return resolve(arch, self.name, self.limits.compute_units, self.limits.max_clock_mhz, self.peak_facts)

    @cached_property
    def token(self) -> str:
        """`vendor/kind/evidence/key`, from the strongest physical evidence of the device, which names the same one
        across discoveries."""
        found = (("uuid", self.uuid), ("pci", self.pci_bus_id), ("registry", self.registry_id))
        evidence, key = next(((name, key) for name, key in found if key is not None), ("host", short_hostname()))
        return f"{self.vendor.name.lower()}/{self.kind}/{evidence}/{key}"

    @cached_property
    def row(self) -> Target | None:
        """The hand-written row the architecture names, or None for one without a row."""
        if self.architecture is not None:
            with suppress(KeyError):
                return Target.of(self.architecture)
        return None

    @cached_property
    def target(self) -> Target | None:
        """What this device's kernels compile for: its row, corrected by the driver's features, opt-in shared bytes,
        warp size and thread slots."""
        if self.row is None:
            return None
        limits = self.limits
        return self.row.refined(
            self.feature_facts,
            shared_bytes=limits.shared_memory_per_block_optin,
            warp_size=limits.subgroup_size,
            thread_slots=(limits.compute_units or 0) * (limits.max_threads_per_multiprocessor or self.row.unit_threads),
        )

    def clock_mhz(self) -> float | None:
        """The clock now, or None where the driver does not say."""
        return None

    def during(self, work: Callable[[], None]) -> Reading:
        """Run `work` and read the sensors over it."""
        work()
        return Reading(clock_mhz=self.clock_mhz())
