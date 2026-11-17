"""Optional Apple private readers; failures have no reading."""

import ctypes
import struct

from ..libraries import Libraries, LibraryHandle, LibraryNotFound


def registry_int(property_name: str, child: str | None = None) -> int | None:
    try:
        return _registry_int(property_name, child)
    except OSError, LibraryNotFound, AttributeError, ValueError, ctypes.ArgumentError:
        return None


def _registry_int(property_name: str, child: str | None) -> int | None:
    """Read the AGXAccelerator core count, releasing every owned CF handle."""
    io, cf = Libraries.load("iokit").handle, Libraries.load("corefoundation").handle
    io.IOServiceMatching.restype = ctypes.c_void_p
    io.IOServiceMatching.argtypes = [ctypes.c_char_p]
    io.IOServiceGetMatchingService.restype = ctypes.c_uint32
    io.IOServiceGetMatchingService.argtypes = [ctypes.c_uint32, ctypes.c_void_p]
    io.IORegistryEntryCreateCFProperty.restype = ctypes.c_void_p
    io.IORegistryEntryCreateCFProperty.argtypes = [ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32]
    io.IOObjectRelease.argtypes = [ctypes.c_uint32]
    cf.CFStringCreateWithCString.restype = ctypes.c_void_p
    cf.CFStringCreateWithCString.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint32]
    cf.CFNumberGetValue.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
    cf.CFNumberGetValue.restype = ctypes.c_bool
    cf.CFGetTypeID.restype = ctypes.c_ulong
    cf.CFGetTypeID.argtypes = [ctypes.c_void_p]
    cf.CFNumberGetTypeID.restype = ctypes.c_ulong
    cf.CFRelease.argtypes = [ctypes.c_void_p]
    service = io.IOServiceGetMatchingService(0, io.IOServiceMatching(b"AGXAccelerator"))
    if not service:
        return None
    key = cf.CFStringCreateWithCString(None, property_name.encode(), 0x08000100)
    value = io.IORegistryEntryCreateCFProperty(service, key, None, 0)
    child_key = None
    try:
        number = value
        if child is not None and value:
            cf.CFDictionaryGetTypeID.restype = ctypes.c_ulong
            if cf.CFGetTypeID(value) != cf.CFDictionaryGetTypeID():
                return None
            cf.CFDictionaryGetValue.restype = ctypes.c_void_p
            cf.CFDictionaryGetValue.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            child_key = cf.CFStringCreateWithCString(None, child.encode(), 0x08000100)
            number = cf.CFDictionaryGetValue(value, child_key)
        if not number or cf.CFGetTypeID(number) != cf.CFNumberGetTypeID():
            return None
        result = ctypes.c_int64()
        return result.value if cf.CFNumberGetValue(number, 4, ctypes.byref(result)) else None
    finally:
        if child_key:
            cf.CFRelease(child_key)
        if value:
            cf.CFRelease(value)
        cf.CFRelease(key)
        io.IOObjectRelease(service)


def gpu_core_count() -> int | None:
    return registry_int("gpu-core-count")


def performance_cores() -> tuple[int | None, int | None]:
    def read(name: bytes) -> int | None:
        try:
            call = Libraries.load("libsystem").handle.sysctlbyname
            value, size = ctypes.c_uint64(), ctypes.c_size_t(8)
            if call(name, ctypes.byref(value), ctypes.byref(size), None, 0):
                return None
            return value.value
        except OSError, LibraryNotFound, AttributeError, ValueError:
            return None

    return read(b"hw.perflevel0.physicalcpu"), read(b"hw.perflevel1.physicalcpu")


def cpu_brand() -> str | None:
    """The CPU brand string, such as `Apple M4 Pro`, read from sysctl; None when the read fails."""
    try:
        call = Libraries.load("libsystem").handle.sysctlbyname
        size = ctypes.c_size_t()
        if call(b"machdep.cpu.brand_string", None, ctypes.byref(size), None, 0):
            return None
        text = ctypes.create_string_buffer(size.value)
        if call(b"machdep.cpu.brand_string", text, ctypes.byref(size), None, 0):
            return None
        return text.value.decode()
    except OSError, LibraryNotFound, AttributeError, ValueError:
        return None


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
