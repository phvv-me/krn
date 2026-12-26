import tomllib
from collections.abc import Callable, Mapping
from dataclasses import field
from enum import StrEnum, auto
from math import isfinite
from pathlib import Path
from types import MappingProxyType

from .._internals.dataclass import value

GIGA = 1e9
PUBLISHED = tomllib.loads(Path(__file__).with_suffix(".toml").read_text())
RATES: Mapping[str, Mapping[str, float]] = PUBLISHED["rates"]
MEMORY_GBS: Mapping[str, float] = PUBLISHED["memory_gbs"]
CLOCK_MHZ: Mapping[str, float] = PUBLISHED["clock_mhz"]


class PeakSource(StrEnum):
    LIBRARY = auto()
    TABLE = auto()
    MEASURED = auto()


@value
class PeakRates:
    """Decimal GB/s and GFLOP/s (integer dtypes: GOP/s), with no sparse multiplier.

    clock_mhz: the clock the FLOP rates hold at, which a rate at another clock scales with."""

    memory_bandwidth_gbs: float | None = None
    flops: Mapping[str, float] = field(default_factory=dict, hash=False)
    memory_bandwidth_source: PeakSource | None = None
    flops_sources: Mapping[str, PeakSource] = field(default_factory=dict, hash=False)
    clock_mhz: float | None = None

    def __post_init__(self) -> None:
        if (self.memory_bandwidth_gbs is None) != (self.memory_bandwidth_source is None):
            raise ValueError("bandwidth and its source must be supplied together")
        if self.flops.keys() != self.flops_sources.keys():
            raise ValueError("each FLOP rate must have exactly one source")
        values = tuple(self.flops.values())
        values += tuple(rate for rate in (self.memory_bandwidth_gbs, self.clock_mhz) if rate is not None)
        if any(not isfinite(value) or value <= 0 for value in values):
            raise ValueError("peak rates must be positive and finite")
        self.__dict__["flops"] = MappingProxyType(dict(self.flops))
        self.__dict__["flops_sources"] = MappingProxyType(dict(self.flops_sources))

    def seconds(self, flops: float = 0.0, dtype: str = "f32", nbytes: float = 0.0) -> float | None:
        """The least seconds the device takes for `flops` operations of `dtype` and `nbytes` moved in memory.

        None where a rate it needs is unknown. It is the size of a problem in the device's own time, which a route's
        rule compares with a launch (a problem under a few microseconds is its launch, whatever body runs it)."""
        rate, memory = self.flops.get(dtype), self.memory_bandwidth_gbs
        if (flops and rate is None) or (nbytes and memory is None):
            return None
        return (flops / (rate * GIGA) if flops and rate else 0.0) + (
            nbytes / (memory * GIGA) if nbytes and memory else 0.0
        )

    def raised_by(self, measured: PeakRates) -> PeakRates:
        """These rates, each replaced with its source by a measured one that is larger or fills a gap.

        A measurement only raises a peak: a stack that reaches 80% of a published rate has not shown the device cannot
        do the rest, and a lowered ceiling would call a faster library's row impossible."""
        memory, memory_source = self.memory_bandwidth_gbs, self.memory_bandwidth_source
        if measured.memory_bandwidth_gbs is not None and (memory is None or measured.memory_bandwidth_gbs > memory):
            memory, memory_source = measured.memory_bandwidth_gbs, measured.memory_bandwidth_source
        raised = {dtype: rate for dtype, rate in measured.flops.items() if rate > self.flops.get(dtype, 0.0)}
        return PeakRates(
            memory_bandwidth_gbs=memory,
            memory_bandwidth_source=memory_source,
            flops={**self.flops, **raised},
            flops_sources={**self.flops_sources, **{dtype: measured.flops_sources[dtype] for dtype in raised}},
            clock_mhz=self.clock_mhz,
        )


def positive(read: Callable[[], float | None]) -> float | None:
    """Unavailable properties and unsupported/sentinel values are unknown."""
    try:
        value = read()
        return float(value) if value is not None and isfinite(value) and 0 < value < 2**64 - 1 else None
    except AttributeError, KeyError, RuntimeError, OSError, ValueError, TypeError:
        return None


def bandwidth(clock_khz: float | None, bus_bits: float | None, transfers: int = 2) -> PeakRates:
    """Memory clock * transfers a cycle * bus bits / 8, in decimal GB/s.

    transfers: 2 for a DDR clock, 1 where the driver reports the transfer rate as the clock."""
    if clock_khz is None or bus_bits is None:
        return PeakRates()
    return PeakRates(
        memory_bandwidth_gbs=clock_khz * transfers * bus_bits / 8 / 1e6,
        memory_bandwidth_source=PeakSource.LIBRARY,
    )


def resolve(arch: str, name: str, units: int | None, clock_mhz: float | None, library: PeakRates) -> PeakRates:
    """Prefer library values individually; fill only known table quantities."""
    product = name.removeprefix("NVIDIA ").removeprefix("GeForce ")
    row = RATES.get(f"{arch} {product}", RATES.get(arch, {}))
    clock_mhz = clock_mhz or CLOCK_MHZ.get(arch)
    cycles = (units or 0) * (clock_mhz or 0.0) / 1000
    rates = {dtype: ops * cycles for dtype, ops in row.items()} if cycles > 0 else {}
    memory, memory_source = library.memory_bandwidth_gbs, library.memory_bandwidth_source
    if memory is None and (found := MEMORY_GBS.get(name)) is not None:
        memory, memory_source = found, PeakSource.TABLE
    return PeakRates(
        memory_bandwidth_gbs=memory,
        memory_bandwidth_source=memory_source,
        flops=rates | dict(library.flops),
        flops_sources=dict.fromkeys(rates, PeakSource.TABLE) | dict(library.flops_sources),
        clock_mhz=clock_mhz if rates or library.flops else None,
    )
