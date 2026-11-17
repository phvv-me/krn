"""The Apple GPU's counters, read through IOReport without root: the energy it used and the time it spent at each clock.

IOReport is the private interface `powermetrics` reads; a process may subscribe to it without privilege. Two channels
are read here: `GPU Energy` of the energy model, and the residency of the GPU's performance states, whose clocks are
the `voltage-states9` table of the power manager node in the IO registry. A reading is the difference of two samples,
so it describes exactly the work that ran between them.
"""

import ctypes
import struct
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import ExitStack
from functools import partial
from itertools import pairwise

from ..libraries import Libraries, LibraryHandle
from .activity import GPUActivity

type Call = Callable[..., int | None]
type CType = type[
    ctypes.c_void_p
    | ctypes.c_char_p
    | ctypes.c_long
    | ctypes.c_uint32
    | ctypes.c_uint64
    | ctypes.c_int32
    | ctypes.c_int64
    | ctypes.c_bool
]
type Signature = tuple[CType | None, tuple[CType, ...]]  # the result type, then the argument types

_POINTER = ctypes.c_void_p
_UTF8 = 0x08000100  # kCFStringEncodingUTF8
_JOULES = {"nJ": 1e-9, "uJ": 1e-6, "mJ": 1e-3, "J": 1.0}
_HZ_PER_MHZ = 1e6
_NAME_BYTES = 256
_ENERGY_GROUP, _ENERGY_CHANNEL = b"Energy Model", "GPU Energy"
_STATES_GROUP, _STATES_SUBGROUP = b"GPU Stats", b"GPU Performance States"
_CLOCKS_NODE, _CLOCKS_PROPERTY = b"pmgr", b"voltage-states9"  # (hertz, millivolts) pairs of uint32, one per state
_CF: Mapping[str, Signature] = {
    "CFArrayGetCount": (ctypes.c_long, (_POINTER,)),
    "CFArrayGetValueAtIndex": (_POINTER, (_POINTER, ctypes.c_long)),
    "CFDataGetBytePtr": (_POINTER, (_POINTER,)),
    "CFDataGetLength": (ctypes.c_long, (_POINTER,)),
    "CFDictionaryGetValue": (_POINTER, (_POINTER, _POINTER)),
    "CFRelease": (None, (_POINTER,)),
    "CFStringCreateWithCString": (_POINTER, (_POINTER, ctypes.c_char_p, ctypes.c_uint32)),
    "CFStringGetCString": (ctypes.c_bool, (_POINTER, ctypes.c_char_p, ctypes.c_long, ctypes.c_uint32)),
}
_IOKIT: Mapping[str, Signature] = {
    "IORegistryEntryCreateCFProperty": (_POINTER, (ctypes.c_uint32, _POINTER, _POINTER, ctypes.c_uint32)),
    "IOServiceGetMatchingService": (ctypes.c_uint32, (ctypes.c_uint32, _POINTER)),
    "IOServiceNameMatching": (_POINTER, (ctypes.c_char_p,)),
}
_REPORT: Mapping[str, Signature] = {
    "IOReportChannelGetChannelName": (_POINTER, (_POINTER,)),
    "IOReportChannelGetUnitLabel": (_POINTER, (_POINTER,)),
    "IOReportCopyChannelsInGroup": (_POINTER, (_POINTER, _POINTER, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64)),
    "IOReportCreateSamples": (_POINTER, (_POINTER, _POINTER, _POINTER)),
    "IOReportCreateSamplesDelta": (_POINTER, (_POINTER, _POINTER, _POINTER)),
    "IOReportCreateSubscription": (_POINTER, (_POINTER, _POINTER, _POINTER, ctypes.c_uint64, _POINTER)),
    "IOReportMergeChannels": (None, (_POINTER, _POINTER, _POINTER)),
    "IOReportSimpleGetIntegerValue": (ctypes.c_int64, (_POINTER, ctypes.c_int32)),
    "IOReportStateGetCount": (ctypes.c_int32, (_POINTER,)),
    "IOReportStateGetResidency": (ctypes.c_int64, (_POINTER, ctypes.c_int32)),
}


def _calls(library: LibraryHandle, signatures: Mapping[str, Signature]) -> dict[str, Call]:
    """The named functions of `library` with their types set, each taken by item so it is krn's own."""
    calls: dict[str, Call] = {}
    for name, (restype, argtypes) in signatures.items():
        call = library[name]
        call.restype, call.argtypes = restype, list(argtypes)
        calls[name] = call
    return calls


class GPUCounters:
    """One subscription to the GPU's energy and performance-state channels, held for the life of the process.

    Building it raises `OSError`, `LibraryNotFound`, `AttributeError` or `ValueError` where the host has no IOReport or
    no such channels, which a caller answers by giving no reading."""

    def __init__(self) -> None:
        self._cf = _calls(Libraries.load("corefoundation").handle, _CF)
        self._report = _calls(Libraries.load("ioreport").handle, _REPORT)
        self._key = self._string(b"IOReportChannels")
        self._subscribed = _POINTER()
        self._subscription = self._subscribe()
        self.clocks_mhz = self._clock_table()

    def _between(self, owned: ExitStack, before: tuple[int, float], after: tuple[int, float]) -> GPUActivity:
        """What the GPU did between two marks, each a sample and the host time it was taken at."""
        difference = self._owned(owned, self._report["IOReportCreateSamplesDelta"](before[0], after[0], None))
        channels = self._cf["CFDictionaryGetValue"](difference, self._key)
        count = self._cf["CFArrayGetCount"](channels) or 0 if channels else 0
        found = [self._cf["CFArrayGetValueAtIndex"](channels, index) for index in range(count)]
        return GPUActivity(seconds=after[1] - before[1], joules=self._joules(found), residency=self._residency(found))

    def _clock_table(self) -> tuple[float, ...]:
        """The clock of each GPU performance state in MHz, the off state first, from the power manager's node."""
        iokit = _calls(Libraries.load("iokit").handle, _IOKIT)
        service = iokit["IOServiceGetMatchingService"](0, iokit["IOServiceNameMatching"](_CLOCKS_NODE))
        read = iokit["IORegistryEntryCreateCFProperty"]
        data = read(service, self._string(_CLOCKS_PROPERTY), None, 0) if service else None
        if not data:
            raise ValueError("the power manager node gives no GPU clock table")
        raw = ctypes.string_at(self._handle(self._cf["CFDataGetBytePtr"](data)), self._cf["CFDataGetLength"](data) or 0)
        words = struct.unpack(f"<{len(raw) // 4}I", raw)
        return tuple(hertz / _HZ_PER_MHZ for hertz in words[0::2])

    def _handle(self, handle: int | None) -> int:
        if not handle:
            raise ValueError("IOReport returned no handle")
        return handle

    def _joules(self, channels: Sequence[int | None]) -> float | None:
        """The energy of the `GPU Energy` channel in joules, None with no such channel or an unknown unit."""
        for channel in channels:
            if self._read(self._report["IOReportChannelGetChannelName"](channel)) == _ENERGY_CHANNEL:
                scale = _JOULES.get(self._read(self._report["IOReportChannelGetUnitLabel"](channel)))
                counted = self._report["IOReportSimpleGetIntegerValue"](channel, 0) or 0
                return None if scale is None else counted * scale
        return None

    def _mark(self, owned: ExitStack, marks: list[tuple[int, float]]) -> None:
        """Add one mark: a sample the reading owns, with the host time it was taken at."""
        sample = self._report["IOReportCreateSamples"](self._subscription, self._subscribed, None)
        marks.append((self._owned(owned, sample), time.perf_counter()))

    def _owned(self, owned: ExitStack, handle: int | None) -> int:
        """A handle this reading owns, released when the reading ends."""
        owned.callback(self._cf["CFRelease"], self._handle(handle))
        return self._handle(handle)

    def _poll(self, mark: Callable[[], None], finished: threading.Event, every: float | None) -> None:
        """Mark every `every` seconds until the work has finished; with no period there is nothing to mark."""
        while every is not None and not finished.wait(every):
            mark()

    def _read(self, text: int | None) -> str:
        buffer = ctypes.create_string_buffer(_NAME_BYTES)
        return (
            buffer.value.decode() if text and self._cf["CFStringGetCString"](text, buffer, _NAME_BYTES, _UTF8) else ""
        )

    def _residency(self, channels: Sequence[int | None]) -> tuple[tuple[float, float], ...]:
        """The share of the time at each clock, from the channel with one state per clock of the table."""
        count, spent = self._report["IOReportStateGetCount"], self._report["IOReportStateGetResidency"]
        for channel in channels:
            if count(channel) == len(self.clocks_mhz):
                ticks = [spent(channel, state) or 0 for state in range(len(self.clocks_mhz))]
                total = sum(ticks)
                shares = zip(self.clocks_mhz, ticks, strict=True)
                return tuple((clock, each / total) for clock, each in shares if each) if total else ()
        return ()

    def _string(self, text: bytes) -> int:
        """A CoreFoundation string of `text`, kept for the life of the process."""
        return self._handle(self._cf["CFStringCreateWithCString"](None, text, _UTF8))

    def _subscribe(self) -> int:
        """Subscribe to the energy model and the performance states, merged into one channel set."""
        group = self._report["IOReportCopyChannelsInGroup"]
        energy = self._handle(group(self._string(_ENERGY_GROUP), None, 0, 0, 0))
        states = self._handle(group(self._string(_STATES_GROUP), self._string(_STATES_SUBGROUP), 0, 0, 0))
        self._report["IOReportMergeChannels"](energy, states, None)
        create = self._report["IOReportCreateSubscription"]
        return self._handle(create(None, energy, ctypes.addressof(self._subscribed), 0, None))  # out: the channels

    def during(self, work: Callable[[], None], every: float | None = None) -> tuple[GPUActivity, ...]:
        """Run `work` and return what the GPU did meanwhile, in slices of `every` seconds when given.

        A second thread takes the samples between the slices while this one runs `work`. One sample takes about
        3.5 ms in the kernel (M4 Pro, 2026-11-14), so a slice is no shorter than that whatever the period, and the
        energy channel moves about every 10 ms. On a free-threaded build the two threads never wait for each other;
        with the GIL a sample can wait for the thread that holds it."""
        marks: list[tuple[int, float]] = []
        finished = threading.Event()
        with ExitStack() as owned:
            mark = partial(self._mark, owned, marks)
            sampler = threading.Thread(target=self._poll, args=(mark, finished, every), name="krn-gpu-counters")
            mark()
            sampler.start()
            try:
                work()
            finally:
                finished.set()
                sampler.join()
            mark()
            return tuple(self._between(owned, before, after) for before, after in pairwise(marks))
