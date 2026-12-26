import ctypes
import struct
import subprocess
from contextlib import suppress
from functools import cache

from ..libraries import Libraries, LibraryHandle, LibraryNotFound
from .registry import registry_int

_UNANSWERED = (OSError, LibraryNotFound, AttributeError, ValueError)


def gpu_core_count() -> int | None:
    return registry_int("AGXAccelerator", "gpu-core-count")


@cache
def neural_engine_count() -> int:
    """The Neural Engines of the chip: two on an Ultra, and one where the driver lists no number."""
    return registry_int("H1xANELoadBalancer", "DeviceProperties", "ANEDevicePropertyNumANEs") or 1


def _number(name: str) -> int | None:
    call = Libraries.load("libsystem").handle.sysctlbyname
    number, size = ctypes.c_uint64(), ctypes.c_size_t(ctypes.sizeof(ctypes.c_uint64))
    return None if call(name.encode(), ctypes.byref(number), ctypes.byref(size), None, 0) else number.value


def _text(name: str) -> str | None:
    call = Libraries.load("libsystem").handle.sysctlbyname
    size = ctypes.c_size_t()
    if call(name.encode(), None, ctypes.byref(size), None, 0):
        return None
    text = ctypes.create_string_buffer(size.value)
    return None if call(name.encode(), text, ctypes.byref(size), None, 0) else text.value.decode()


def sysctl_int(name: str) -> int | None:
    """An integer sysctl such as `hw.l2cachesize`; None when the OS has no such key."""
    with suppress(*_UNANSWERED):
        return _number(name)
    return None


def sysctl_text(name: str) -> str | None:
    """A string sysctl such as `machdep.cpu.brand_string`; None when the OS has no such key."""
    with suppress(*_UNANSWERED):
        return _text(name)
    return None


def cpu_features() -> frozenset[str]:
    """The Arm features sysctl reports for the CPU (`hw.optional.arm`), such as `fp16`, `i8mm` and `sme2`.

    Each is lowercased without its `FEAT_` prefix. The set is empty when sysctl does not answer."""
    try:
        listing = subprocess.run(
            ["/usr/sbin/sysctl", "hw.optional.arm"], capture_output=True, text=True, check=True, timeout=5
        ).stdout
    except OSError, subprocess.SubprocessError:
        return frozenset()
    return frozenset(
        name.removeprefix("hw.optional.arm.").removeprefix("FEAT_").lower()
        for name, _, flag in (line.partition(": ") for line in listing.splitlines())
        if flag.strip() == "1"
    )


class SMCKeyInfo(ctypes.Structure):
    _fields_ = [("data_size", ctypes.c_uint32), ("data_type", ctypes.c_uint32), ("attributes", ctypes.c_uint8)]


class SMCKeyData(ctypes.Structure):
    _fields_ = [
        ("key", ctypes.c_uint32),
        ("version", ctypes.c_uint8 * 6),
        ("limit", ctypes.c_uint8 * 16),
        ("info", SMCKeyInfo),
        ("result", ctypes.c_uint8),
        ("status", ctypes.c_uint8),
        ("command", ctypes.c_uint8),
        ("index", ctypes.c_uint32),
        ("data", ctypes.c_uint8 * 32),
    ]


def gpu_temperature() -> float | None:
    """Read GPU-attributed SMC float keys; system fans have no GPU attribution."""
    try:
        return _gpu_temperature()
    except OSError, LibraryNotFound, AttributeError, ValueError, ctypes.ArgumentError:
        return None


def _gpu_temperature() -> float | None:
    io, libc = Libraries.load("iokit").handle, Libraries.load("libsystem").handle
    io.IOServiceMatching.restype = ctypes.c_void_p
    io.IOServiceMatching.argtypes = [ctypes.c_char_p]
    io.IOServiceGetMatchingService.argtypes = [ctypes.c_uint32, ctypes.c_void_p]
    io.IOServiceGetMatchingService.restype = ctypes.c_uint32
    io.IOServiceOpen.argtypes = [ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32)]
    io.IOConnectCallStructMethod.argtypes = [
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_size_t),
    ]
    io.IOObjectRelease.argtypes = [ctypes.c_uint32]
    io.IOServiceClose.argtypes = [ctypes.c_uint32]
    libc.mach_task_self.restype = ctypes.c_uint32
    service = io.IOServiceGetMatchingService(0, io.IOServiceMatching(b"AppleSMC"))
    if not service:
        return None
    connection = ctypes.c_uint32()
    try:
        if io.IOServiceOpen(service, libc.mach_task_self(), 0, ctypes.byref(connection)):
            return None
        try:
            values = [_smc_float(io, connection.value, key) for key in ("Tg04", "Tg05", "Tg0K", "Tg0L", "Tg0R", "Tg0S")]
            return max((v for v in values if v is not None and 0 < v < 150), default=None)
        finally:
            io.IOServiceClose(connection.value)
    finally:
        io.IOObjectRelease(service)


def _smc_float(io: LibraryHandle, connection: int, key: str) -> float | None:
    request, response = SMCKeyData(), SMCKeyData()
    request.key, request.command = int.from_bytes(key.encode(), "big"), 9
    size = ctypes.c_size_t(ctypes.sizeof(response))
    call = io.IOConnectCallStructMethod
    if call(connection, 2, ctypes.byref(request), ctypes.sizeof(request), ctypes.byref(response), ctypes.byref(size)):
        return None
    if response.result or response.info.data_size != 4 or response.info.data_type != int.from_bytes(b"flt ", "big"):
        return None
    request.info, request.command = response.info, 5
    if call(connection, 2, ctypes.byref(request), ctypes.sizeof(request), ctypes.byref(response), ctypes.byref(size)):
        return None
    return None if response.result else struct.unpack("<f", bytes(response.data[:4]))[0]
