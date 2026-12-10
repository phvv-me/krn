import ctypes
from collections.abc import Callable, Generator, Iterable
from contextlib import AbstractContextManager, contextmanager, suppress
from functools import cache

from ..libraries import Libraries, LibraryHandle, LibraryNotFound

_UTF8 = 0x08000100
_SINT64 = 4
_IOKIT = {
    "IOServiceMatching": (ctypes.c_void_p, [ctypes.c_char_p]),
    "IOServiceGetMatchingService": (ctypes.c_uint32, [ctypes.c_uint32, ctypes.c_void_p]),
    "IORegistryEntryCreateCFProperty": (
        ctypes.c_void_p,
        [ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32],
    ),
    "IOObjectRelease": (ctypes.c_int, [ctypes.c_uint32]),
}
_COREFOUNDATION = {
    "CFStringCreateWithCString": (ctypes.c_void_p, [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint32]),
    "CFStringGetCString": (ctypes.c_bool, [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_long, ctypes.c_uint32]),
    "CFNumberGetValue": (ctypes.c_bool, [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]),
    "CFDictionaryGetValue": (ctypes.c_void_p, [ctypes.c_void_p, ctypes.c_void_p]),
    "CFGetTypeID": (ctypes.c_ulong, [ctypes.c_void_p]),
    "CFDictionaryGetTypeID": (ctypes.c_ulong, []),
    "CFNumberGetTypeID": (ctypes.c_ulong, []),
    "CFStringGetTypeID": (ctypes.c_ulong, []),
    "CFRelease": (None, [ctypes.c_void_p]),
}


@cache
def _frameworks() -> tuple[LibraryHandle, LibraryHandle]:
    """IOKit and CoreFoundation with the signatures the readers call."""
    handles = Libraries.load("iokit").handle, Libraries.load("corefoundation").handle
    for handle, signatures in zip(handles, (_IOKIT, _COREFOUNDATION), strict=True):
        for name, (result, arguments) in signatures.items():
            function = getattr(handle, name)
            function.restype, function.argtypes = result, arguments
    return handles


@contextmanager
def _owned(release: Callable[[int], object], ref: int | None) -> Generator[int | None]:
    """`ref` for the block, released at its end unless it is null."""
    try:
        yield ref
    finally:
        if ref:
            release(ref)


def _key(cf: LibraryHandle, text: str) -> AbstractContextManager[int | None]:
    """A CFString of `text` for the block."""
    return _owned(cf.CFRelease, cf.CFStringCreateWithCString(None, text.encode(), _UTF8))


def _decoded(cf: LibraryHandle, ref: int) -> int | str | None:
    """The value of a CFNumber or CFString; None for any other kind."""
    kind = cf.CFGetTypeID(ref)
    if kind == cf.CFNumberGetTypeID():
        number = ctypes.c_int64()
        return number.value if cf.CFNumberGetValue(ref, _SINT64, ctypes.byref(number)) else None
    if kind == cf.CFStringGetTypeID():
        text = ctypes.create_string_buffer(256)
        return text.value.decode() if cf.CFStringGetCString(ref, text, len(text), _UTF8) else None
    return None


def _walk(cf: LibraryHandle, node: int | None, path: Iterable[str]) -> int | str | None:
    """The value at `path` inside the dictionary `node`, or that of `node` itself when the path is empty."""
    for key in path:
        if not node or cf.CFGetTypeID(node) != cf.CFDictionaryGetTypeID():
            return None
        with _key(cf, key) as name:
            node = cf.CFDictionaryGetValue(node, name)
    return _decoded(cf, node) if node else None


def _property(io: LibraryHandle, cf: LibraryHandle, service: int, name: str) -> int | None:
    """The CF object of a property of `service`, which the caller releases; None where it has none."""
    with _key(cf, name) as key:
        return io.IORegistryEntryCreateCFProperty(service, key, None, 0)


def _registry_value(service_class: str, key: str, path: Iterable[str]) -> int | str | None:
    io, cf = _frameworks()
    service = io.IOServiceGetMatchingService(0, io.IOServiceMatching(service_class.encode()))
    with _owned(io.IOObjectRelease, service):
        if not service:
            return None
        with _owned(cf.CFRelease, _property(io, cf, service, key)) as root:
            return _walk(cf, root, path)


def registry_value(service_class: str, key: str, *path: str) -> int | str | None:
    """A property of the first IORegistry service of a class, or a value inside a dictionary property.

    registry_value("AGXAccelerator", "gpu-core-count") reads a property, and the `path` names the keys of the
    dictionaries below it. None where the service or a key is not there."""
    with suppress(OSError, LibraryNotFound, AttributeError, ValueError, ctypes.ArgumentError):
        return _registry_value(service_class, key, path)
    return None


def registry_int(service_class: str, key: str, *path: str) -> int | None:
    """`registry_value` where it is a number, else None."""
    found = registry_value(service_class, key, *path)
    return found if isinstance(found, int) else None


def registry_text(service_class: str, key: str, *path: str) -> str | None:
    """`registry_value` where it is a string, else None."""
    found = registry_value(service_class, key, *path)
    return found if isinstance(found, str) else None
