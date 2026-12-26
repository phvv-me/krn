"""Check Linux GPU libraries and device enumeration without launching a kernel."""

import ctypes as ct
import logging
import os
from pathlib import Path

from llvmlite import binding as llvm

log = logging.getLogger(__name__)


def require(code: int, operation: str) -> None:
    if code:
        raise RuntimeError(f"{operation} returned {code:#x}")


def amd() -> int:
    """Enumerate HIP devices and check both compiler dependencies."""
    if not os.access("/dev/kfd", os.R_OK | os.W_OK):
        raise PermissionError("HIP needs read and write access to /dev/kfd")
    ct.CDLL("libhsa-runtime64.so.1")
    ct.CDLL("libamd_comgr.so.3")
    hip = ct.CDLL("libamdhip64.so.7")
    hip.hipGetDeviceCount.argtypes = [ct.POINTER(ct.c_int)]
    hip.hipGetDeviceCount.restype = ct.c_int
    count = ct.c_int()
    require(hip.hipGetDeviceCount(ct.byref(count)), "hipGetDeviceCount")
    return count.value


class DriverType(ct.Structure):
    _fields_ = [("stype", ct.c_uint32), ("next", ct.c_void_p), ("flags", ct.c_uint32)]


def intel() -> int:
    """Count GPU devices exposed by Level Zero."""
    ze = ct.CDLL("libze_loader.so.1")
    desc = DriverType(0x00020021, None, 1)
    ze.zeInitDrivers.argtypes = [ct.POINTER(ct.c_uint32), ct.POINTER(ct.c_void_p), ct.POINTER(DriverType)]
    ze.zeDeviceGet.argtypes = [ct.c_void_p, ct.POINTER(ct.c_uint32), ct.POINTER(ct.c_void_p)]
    ze.zeInitDrivers.restype = ze.zeDeviceGet.restype = ct.c_uint32
    count = ct.c_uint32()
    require(ze.zeInitDrivers(ct.byref(count), None, ct.byref(desc)), "zeInitDrivers")
    drivers = (ct.c_void_p * count.value)()
    require(ze.zeInitDrivers(ct.byref(count), drivers, ct.byref(desc)), "zeInitDrivers")
    total = 0
    for driver in drivers:
        devices = ct.c_uint32()
        require(ze.zeDeviceGet(driver, ct.byref(devices), None), "zeDeviceGet")
        total += devices.value
    return total


def main() -> int:
    llvm.initialize_all_targets()
    for device in Path("/sys/class/drm").glob("renderD*/device"):
        log.info(
            "%s %s %s",
            device.parent.name,
            (device / "vendor").read_text().strip(),
            (device / "device").read_text().strip(),
        )
    failed = False
    for probe, triple in ((amd, "amdgcn-amd-amdhsa"), (intel, "spirv64-unknown-unknown")):
        try:
            llvm.Target.from_triple(triple)
            count = probe()
            if not count:
                raise RuntimeError("no GPU visible")
            log.info("%s available, %d runtime device(s)", triple, count)
        except (OSError, RuntimeError, AttributeError) as error:
            log.error("%s unavailable: %s", triple, error)
            failed = True
    return int(failed)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    raise SystemExit(main())
