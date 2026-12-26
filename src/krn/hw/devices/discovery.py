"""How krn finds the machine: the host's facts, and each probe of the system's discovery order, whose records of one
physical device merge into one adapter."""

import logging
from collections import Counter
from collections.abc import Callable
from dataclasses import fields, replace
from functools import cache, partial
from importlib import import_module

from patos import value_dispatch

from ..._internals.dataclass import value
from ...errors import ProbeError
from ..enums import Vendor
from ..host import CPU, OS, Limits, Memory, PythonRuntime, Volume
from ..pci import PCI
from ..platforms import system_key
from .base import (
    Adapter,
    DeviceLimits,
    DeviceMemory,
    PCILink,
    Probe,
    ReadingAdapter,
    Sensors,
    descriptor_match,
    same_adapter,
)

logger = logging.getLogger(__name__)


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


def _first[T](primary: T | None, fallback: T | None) -> T | None:
    return primary if primary is not None else fallback


def _fill[T: (DeviceMemory, DeviceLimits, PCILink)](primary: T, fallback: T) -> T:
    """A fact group with each unknown field taken from the fallback group."""
    return replace(
        primary, **{f.name: _first(getattr(primary, f.name), getattr(fallback, f.name)) for f in fields(primary)}
    )


def _merged(primary: ReadingAdapter, fallback: ReadingAdapter) -> ReadingAdapter:
    """One adapter seen by two sources: the primary's readings, its unknown ones from the fallback."""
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
        feature_facts={**fallback.feature_facts, **primary.feature_facts},
        memory_facts=_fill(primary.memory_facts, fallback.memory_facts),
        limit_facts=_fill(primary.limit_facts, fallback.limit_facts),
        pci=_fill(primary.pci, fallback.pci),
        telemetry_reader=partial(_combined, primary.telemetry, fallback.telemetry),
        process_reader=primary.processes if primary.process_reader else fallback.processes,
    )


def _absorb(known: list[ReadingAdapter], found: tuple[ReadingAdapter, ...]) -> tuple[list[ReadingAdapter], list[str]]:
    """Merge one provider's records into the adapters of earlier providers, in place."""
    earlier = tuple(known)
    claims = [tuple(i for i, d in enumerate(earlier) if descriptor_match(d, record)) for record in found]
    owners = Counter(i for indices in claims for i in indices)
    rejected, notes = [], []
    for record, candidates in zip(found, claims, strict=True):
        sole = candidates[0] if len(candidates) == 1 and owners[candidates[0]] == 1 else None
        owner = next((i for i, d in enumerate(earlier) if same_adapter(d, record)), sole)
        if owner is not None:
            known[owner] = _merged(known[owner], record)
        elif not candidates:
            known.append(record)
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
    """An instance of `name` from `krn.hw.devices.<module>`.

    The module is imported only on a platform that probes for it, so a vendor package loads only where it is used."""
    return getattr(import_module(f".{module}", __package__), name)()


@discovery_order.register("Darwin")
def _mac_probes() -> tuple[Probe[ReadingAdapter], ...]:
    return (
        _probe("apple", "AppleProbe"),
        _probe("apple_npu", "AppleNPUProbe"),
        _probe("intel", "IntelProbe"),
        _probe("webgpu", "WGPUProbe"),
    )


@discovery_order.register("Linux")
def _linux_probes() -> tuple[Probe[ReadingAdapter], ...]:
    """Linux's probes, in order.

    Sysman reads the sensors of Intel GPUs alone through the Level Zero loader, so it is left out where the system
    lists no Intel GPU, as `IntelProbe` leaves that loader closed there."""
    sysman = (_probe("sysman", "SysmanProbe"),) if PCI().lists_gpu(Vendor.INTEL) else ()
    return (
        _probe("nv", "NVProbe"),
        _probe("amd", "AMDProbe"),
        _probe("intel", "IntelProbe"),
        *sysman,
        _probe("generic", "DRMProbe"),
        _probe("webgpu", "WGPUProbe"),
    )


@value
class Found:
    """What a process finds of its machine: the host's facts, and the devices its probes report."""

    os: OS
    cpu: CPU
    limits: Limits
    memory: Memory
    volumes: tuple[Volume, ...]
    python: PythonRuntime
    adapters: tuple[Adapter, ...]
    unattributed: tuple[Adapter, ...]
    failures: tuple[str, ...]


def _scanned(probe: Probe[ReadingAdapter]) -> tuple[ReadingAdapter, ...] | str:
    """The records one probe finds, or why it finds none."""
    status = probe.available()
    return tuple(probe.discover()) if status else status.reason or f"{type(probe).__name__}: unavailable"


@cache
def found() -> Found:
    """The host's facts and every probe's devices, found once a process and merged by physical device."""
    adapters: list[ReadingAdapter] = []
    unattributed: list[ReadingAdapter] = []
    failures = []
    for probe in discovery_order(system=system_key()):
        try:
            found = _scanned(probe)
        except (RuntimeError, OSError, ValueError, AttributeError) as error:
            found = f"{type(probe).__name__}: {error}"
            logger.debug("Hardware source unavailable: %s", error)
        if isinstance(found, str):
            failures.append(found)
            continue
        rejected, notes = _absorb(adapters, found)
        unattributed.extend(rejected)
        failures.extend(notes)
    limits = Limits.detect()
    return Found(
        os=OS.detect(),
        cpu=CPU.detect(),
        limits=limits,
        memory=Memory.detect(limits),
        volumes=Volume.detect_all(),
        python=PythonRuntime.detect(),
        adapters=tuple(adapters),
        unattributed=tuple(unattributed),
        failures=tuple(failures),
    )
