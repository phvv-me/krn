"""What macOS counts of the GPU beside Metal: its cores in the IORegistry, its energy and its clocks in IOReport.

PyObjC calls the functions of these two C libraries and turns the objects they return into Python's."""

import ctypes
import struct
import time
from collections.abc import Buffer, Callable
from functools import cache

import objc
from Foundation import NSDictionary

from .base import Reading

_LIBRARIES = "/System/Library/Frameworks/IOKit.framework/IOKit", "/usr/lib/libIOReport.dylib"
_OWNED = {"retval": {"already_cfretained": True}}
_PROPERTY = "IORegistryEntryCreateCFProperty", b"@I@@I", "", _OWNED
_JOULES = {"nJ": 1e-9, "uJ": 1e-6, "mJ": 1e-3, "J": 1.0}
_NUMBERS: dict[str, Callable[..., int]] = {}
_BYTES: dict[str, Callable[..., Buffer]] = {}
_TEXTS: dict[str, Callable[..., str]] = {}
_OBJECTS: dict[str, Callable[..., NSDictionary]] = {}
_PAIRS: dict[str, Callable[..., tuple[NSDictionary, NSDictionary]]] = {}


@cache
def _load() -> None:
    """Load the functions, each into the table of what it returns, under the type encodings of Objective-C."""
    for library in _LIBRARIES:
        ctypes.CDLL(library, ctypes.RTLD_GLOBAL)
    objc.loadBundleFunctions(
        None,
        _NUMBERS,
        [
            _PROPERTY,
            ("IOServiceGetMatchingService", b"II@"),
            ("IOReportSimpleGetIntegerValue", b"q@i"),
            ("IOReportStateGetCount", b"i@"),
            ("IOReportStateGetResidency", b"q@i"),
        ],
    )
    objc.loadBundleFunctions(None, _BYTES, [_PROPERTY])
    objc.loadBundleFunctions(
        None, _TEXTS, [("IOReportChannelGetChannelName", b"@@"), ("IOReportChannelGetUnitLabel", b"@@")]
    )
    objc.loadBundleFunctions(
        None,
        _OBJECTS,
        [
            ("IOServiceMatching", b"@*"),
            ("IOServiceNameMatching", b"@*"),
            ("IOReportMergeChannels", b"v@@@"),
            ("IOReportCopyChannelsInGroup", b"@@@QQQ", "", _OWNED),
            ("IOReportCreateSamples", b"@@@@", "", _OWNED),
            ("IOReportCreateSamplesDelta", b"@@@@", "", _OWNED),
        ],
    )
    objc.loadBundleFunctions(None, _PAIRS, [("IOReportCreateSubscription", b"@@@o^@Q@", "", _OWNED)])


@cache
def gpu_cores() -> int:
    _load()
    service = _NUMBERS["IOServiceGetMatchingService"](0, _OBJECTS["IOServiceMatching"](b"AGXAccelerator"))
    return _NUMBERS["IORegistryEntryCreateCFProperty"](service, "gpu-core-count", None, 0)


class GPUCounters:
    """One subscription to the GPU's energy and performance-state channels, held for the life of the process."""

    def __init__(self) -> None:
        _load()
        channels = _OBJECTS["IOReportCopyChannelsInGroup"]("Energy Model", None, 0, 0, 0)
        states = _OBJECTS["IOReportCopyChannelsInGroup"]("GPU Stats", "GPU Performance States", 0, 0, 0)
        _OBJECTS["IOReportMergeChannels"](channels, states, None)
        self._subscribed = _PAIRS["IOReportCreateSubscription"](None, channels, None, 0, None)
        manager = _NUMBERS["IOServiceGetMatchingService"](0, _OBJECTS["IOServiceNameMatching"](b"pmgr"))
        table = bytes(_BYTES["IORegistryEntryCreateCFProperty"](manager, "voltage-states9", None, 0))
        self._clocks = [hertz / 1e6 for hertz, _ in struct.iter_unpack("<2I", table)]
        """The clock of each performance state in MHz, the off state first."""

    def _sample(self) -> tuple[NSDictionary, float]:
        """The counters now, with the host time they were read at."""
        return _OBJECTS["IOReportCreateSamples"](*self._subscribed, None), time.perf_counter()

    def _residency(self, channel: NSDictionary) -> tuple[tuple[float, float], ...]:
        """The share of the time at each clock. An M5 Ultra has two states past the 14 clocks of its table, which it
        never enters."""
        count, spent = _NUMBERS["IOReportStateGetCount"](channel), _NUMBERS["IOReportStateGetResidency"]
        ticks = [spent(channel, state) for state in range(count)]
        return tuple((clock, each / sum(ticks)) for clock, each in zip(self._clocks, ticks, strict=False) if each)

    def during(self, work: Callable[[], None]) -> Reading:
        """Run `work` and return what the GPU did meanwhile."""
        (before, began), _, (after, ended) = self._sample(), work(), self._sample()
        difference = _OBJECTS["IOReportCreateSamplesDelta"](before, after, None)
        channels = {_TEXTS["IOReportChannelGetChannelName"](each): each for each in difference["IOReportChannels"]}
        energy, residency = channels["GPU Energy"], self._residency(channels["GPUPH"])
        running = sum(share for clock, share in residency if clock)
        return Reading(
            clock_mhz=sum(clock * share for clock, share in residency) / running if running else None,
            clock_residency=residency,
            energy_j=_NUMBERS["IOReportSimpleGetIntegerValue"](energy, 0)
            * _JOULES[_TEXTS["IOReportChannelGetUnitLabel"](energy)],
            window_s=ended - began,
        )
