"""What macOS says of the GPU beside Metal: its cores, in the IORegistry.

PyObjC calls the functions of this C library and turns the objects they return into Python's."""

import ctypes
from collections.abc import Callable

import objc
from Foundation import NSDictionary

_LIBRARY = "/System/Library/Frameworks/IOKit.framework/IOKit"
_OWNED = {"retval": {"already_cfretained": True}}


def gpu_cores() -> int:
    ctypes.CDLL(_LIBRARY, ctypes.RTLD_GLOBAL)
    numbers: dict[str, Callable[..., int]] = {}
    objects: dict[str, Callable[..., NSDictionary]] = {}
    found = ("IORegistryEntryCreateCFProperty", b"@I@@I", "", _OWNED), ("IOServiceGetMatchingService", b"II@")
    objc.loadBundleFunctions(None, numbers, [*found])
    objc.loadBundleFunctions(None, objects, [("IOServiceMatching", b"@*")])
    service = numbers["IOServiceGetMatchingService"](0, objects["IOServiceMatching"](b"AGXAccelerator"))
    return numbers["IORegistryEntryCreateCFProperty"](service, "gpu-core-count", None, 0)
