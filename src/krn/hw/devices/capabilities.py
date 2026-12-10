"""What one device can do, read as attributes by the compiler and printed as a table for a person.

The attributes hold one answer each: the device's driver where it answered at discovery, else the hand-written row of
its architecture in `krn.facts.targets`. The table names each answer's source, and where the driver and the row both
answer and differ it keeps the driver's and names the row's, so a wrong hand-written fact shows itself.
"""

from functools import cached_property

from ..._internals.dataclass import value
from ...facts.targets import Dtype, Feature, Target
from ..enums import DeviceKind, ElementUse, Group, MemoryModel, Source, Vendor
from .base import Adapter, DeviceLimits, DeviceMemory
from .capability import Capability
from .constants import PROBED
from .discovery import found


@value
class Capabilities:
    """Every capability of one device: `features`, `elements`, `libraries`, its memory model and limits.

    Where `hw.devices.probe.probe_compile` ran for the device in this process, the table names each feature its probe
    answered differently from the one kept."""

    adapter: Adapter

    @cached_property
    def _rows(self) -> tuple[Capability, ...]:
        adapter, row, limits, memory = self.adapter, self.adapter.row, self.limits, self.memory
        facts = adapter.feature_facts
        grid = " x ".join(map(str, limits.max_grid)) if limits.max_grid else None
        extensions = (("extensions", " ".join(sorted(adapter.capabilities))),) if self.kind is DeviceKind.CPU else ()
        host = found().cpu if self.kind is DeviceKind.CPU else None
        caches = (
            (
                f"L{cache.level} {cache.kind}" + (f" ({cache.cores})" if cache.cores else ""),
                f"{cache.size:,} x {cache.instances or 1}",
            )
            for cache in (host.caches if host else ())
        )
        processor = (
            (
                ("performance cores", host.performance_cores),
                ("efficiency cores", host.efficiency_cores),
                ("vector bits", host.vector_bits),
                ("streaming vector bits", host.streaming_vector_bits),
                ("cache line bytes", host.cache_line_size),
                *caches,
            )
            if host
            else ()
        )
        return (
            *Capability.each(
                Group.DEVICE,
                Source.DRIVER,
                ("kind", str(self.kind)),
                ("vendor", self.vendor.name.lower()),
                ("name", self.name),
                ("architecture", adapter.architecture),
                *extensions,
            ),
            *Capability.each(Group.LIMITS, Source.DRIVER, *processor),
            *Capability.each(
                Group.DEVICE,
                Source.TABLE,
                ("target", row.arch if row else None),
                ("dialect", row.dialect if row else None),
            ),
            Capability.either(Group.DEVICE, "lanes", limits.subgroup_size, row.warp_size if row else None),
            *Capability.each(
                Group.MEMORY, Source.DERIVED, ("model", str(self.model)), ("shares host", self.shares_host)
            ),
            *Capability.each(
                Group.MEMORY,
                Source.DRIVER,
                ("total", memory.total),
                ("managed", memory.managed),
                ("concurrent managed", memory.concurrent_managed),
                ("pageable host access", memory.system_access),
                ("host page tables", memory.host_page_tables),
                ("coherent", adapter.coherent),
                ("host atomics", memory.host_atomics),
                ("oversubscription", memory.oversubscription),
                ("bus width bits", memory.bus_width_bits),
                ("clock MHz", round(memory.clock_mhz) if memory.clock_mhz else None),
                ("ECC", memory.ecc),
            ),
            Capability.either(
                Group.LIMITS,
                "shared bytes",
                limits.shared_memory_per_block_optin or limits.shared_memory_per_block,
                row.shared_bytes if row else None,
            ),
            *Capability.each(
                Group.LIMITS,
                Source.DRIVER,
                ("compute units", limits.compute_units),
                ("threads a block", limits.max_threads_per_block),
                ("grid", grid),
                ("shared bytes by default", limits.shared_memory_per_block),
                ("shared bytes a multiprocessor", limits.shared_memory_per_multiprocessor),
                ("threads a multiprocessor", limits.max_threads_per_multiprocessor),
                ("registers a block", limits.registers_per_block),
                ("registers a multiprocessor", limits.registers_per_multiprocessor),
                ("blocks a multiprocessor", limits.max_blocks_per_multiprocessor),
                ("constant bytes", limits.constant_memory),
                ("L2 bytes", limits.l2_bytes),
            ),
            *(
                Capability.either(
                    Group.FEATURES,
                    str(feature),
                    facts.get(feature),
                    feature in row.features if row else None,
                    PROBED.get(self.adapter.architecture, {}).get(feature),
                )
                for feature in Feature
            ),
            *Capability.each(
                Group.ELEMENTS,
                Source.TABLE,
                *((str(dtype), ", ".join(sorted(uses))) for dtype, uses in self.elements.items()),
            ),
            *Capability.each(Group.LIBRARIES, Source.TABLE, *((name, True) for name in sorted(self.libraries))),
        )

    @cached_property
    def elements(self) -> dict[Dtype, frozenset[ElementUse]]:
        """Each element type the target holds, with what it does with it; a type it cannot store is absent."""
        target = self.target
        if target is None:
            return {}
        held = {
            ElementUse.STORAGE: target.storage,
            ElementUse.PRODUCT: target.mma,
            ElementUse.CONVERSION: target.convert,
        }
        uses = {dtype: frozenset(use for use, types in held.items() if dtype in types) for dtype in Dtype}
        return {dtype: found for dtype, found in uses.items() if found}

    @cached_property
    def features(self) -> frozenset[Feature]:
        """The features the device has: the driver's answer where it gave one, else the architecture's row."""
        return self.target.features if self.target else frozenset()

    @cached_property
    def libraries(self) -> frozenset[str]:
        return frozenset(self.target.libraries) if self.target else frozenset()

    @property
    def kind(self) -> DeviceKind:
        return self.adapter.kind

    @property
    def limits(self) -> DeviceLimits:
        return self.adapter.limits

    @property
    def memory(self) -> DeviceMemory:
        return self.adapter.memory

    @property
    def model(self) -> MemoryModel:
        return self.adapter.memory_model

    @property
    def name(self) -> str:
        return self.adapter.name

    @property
    def shared_bytes(self) -> int | None:
        """Shared memory a block may take: the driver's opt-in size, else the architecture's row."""
        return self.target.shared_bytes if self.target else self.limits.shared_memory_per_block

    @property
    def shares_host(self) -> bool:
        return self.adapter.shares_host

    @property
    def target(self) -> Target | None:
        return self.adapter.target

    @property
    def vendor(self) -> Vendor:
        return self.adapter.vendor

    def has(self, feature: Feature) -> bool:
        return feature in self.features

    def table(self) -> str:
        """The answers as aligned text under their groups, each with its source and any disagreement."""
        width = max(len(row.name) for row in self._rows)
        lines = [self.adapter.token]
        for group in Group:
            lines.append(f"  {group}")
            lines.extend(
                f"    {row.name:<{width}}  {row.shown:<24}  {row.source}"
                + (f"  ({row.disagreement})" if row.disagreement else "")
                for row in self._rows
                if row.group is group
            )
        return "\n".join(lines)
