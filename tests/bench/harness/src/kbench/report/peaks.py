"""The ceilings a row's speed of light is computed against: the memory bandwidth and one rate per work dtype of
each device. `peaks.toml` keys each machine by the device name its records report, then by where its call ran
(`gpu` or `cpu`), and names each rate's provenance, so a figure never reads as measured when it is a spec or a
derivation. `[sol_unit]` names the dtype of each example, and `[absent]` the reason a device has no rate for a
dtype: a missing rate is never guessed."""

import tomllib
from collections.abc import Mapping
from enum import StrEnum, auto
from pathlib import Path

from .._values import value
from ..placement import RanOn

PEAKS = Path(__file__).with_name("peaks.toml")
DEFAULT_UNIT = "fp32"
NO_RATE = "no peak recorded for this dtype on this device"


class Provenance(StrEnum):
    """Where a peak comes from: a vendor's published figure, a figure computed from published parts, or an achieved
    rate."""

    SPEC = auto()
    DERIVED = auto()
    MEASURED = auto()


class Basis(StrEnum):
    """What a peak measures: the theoretical peak of the hardware, or a rate the machine sustains."""

    THEORETICAL = auto()
    SUSTAINED = auto()


@value
class Rate:
    """One peak in its unit, with its provenance, the page that states it and, for a derived rate, how it is derived."""

    value: float
    kind: Provenance
    basis: Basis
    source: str
    derivation: str = ""


@value
class Peaks:
    """The ceilings of one device: its memory bandwidth in GB/s, its rate per work dtype in its unit (TFLOP/s, or
    TOPS for integers), and the reason each dtype it lacks has no rate."""

    bandwidth: Rate
    rates: Mapping[str, Rate]
    absent: Mapping[str, str]

    def speed_of_light_ns(self, bytes_moved: float, flop: float, unit: str) -> float | None:
        """The shortest time, in nanoseconds, that moving `bytes_moved` and computing `flop` in `unit` can take at these
        ceilings: the slower of the two. None where the device has no rate for the unit."""
        rate = self.rates.get(unit)
        if rate is None:
            return None
        return 1e9 * max(bytes_moved / (self.bandwidth.value * 1e9), flop / (rate.value * 1e12))

    def reason(self, unit: str) -> str:
        """Why the device has no rate for `unit`, as peaks.toml states it."""
        return self.absent.get(unit, NO_RATE)


class PeakTable:
    """The ceilings of every machine in peaks.toml, by device name and where its call ran, and the dtype of each
    example."""

    def __init__(self, text: str) -> None:
        data = tomllib.loads(text)
        absent = data.get("absent", {})
        self.machines = {
            machine: {
                RanOn(ran_on): _peaks(placed, absent.get(machine, {}).get(ran_on, {}))
                for ran_on, placed in placements.items()
            }
            for machine, placements in data["peaks"].items()
        }
        self.units: dict[str, str] = dict(data.get("sol_unit", {}))
        emulated = dict(data.get("emulated", {}))
        self.emulated_reason: str = emulated.pop("reason")
        self.emulated: dict[str, frozenset[str]] = {example: frozenset(routes) for example, routes in emulated.items()}

    @classmethod
    def load(cls) -> PeakTable:
        """The table of the peaks.toml beside this module."""
        return cls(PEAKS.read_text())

    def of(self, machine: str, ran_on: RanOn) -> Peaks | None:
        """The ceilings of the device `machine` names where a call `ran_on`, None where peaks.toml has none."""
        return self.machines.get(machine, {}).get(ran_on)

    def unit_of(self, example: str) -> str:
        """The dtype an example's speed of light is taken against: its `[sol_unit]` entry, fp32 where none is named."""
        return self.units.get(example, DEFAULT_UNIT)

    def is_emulated(self, example: str, language: str) -> bool:
        """Whether a route computes the example's dtype by emulation, so its work has no native peak."""
        return language in self.emulated.get(example, frozenset())


def _peaks(placed: Mapping[str, Mapping[str, float | str]], absent: Mapping[str, str]) -> Peaks:
    rates = {name: _rate(raw) for name, raw in placed.items() if name != "bandwidth"}
    return Peaks(bandwidth=_rate(placed["bandwidth"]), rates=rates, absent=dict(absent))


def _rate(raw: Mapping[str, float | str]) -> Rate:
    return Rate(
        value=float(raw["value"]),
        kind=Provenance(raw["kind"]),
        basis=Basis(raw["basis"]),
        source=str(raw["source"]),
        derivation=str(raw.get("derivation", "")),
    )
