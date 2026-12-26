"""zeInitDrivers called twice in one process on a machine with the Level Zero loader and no Intel GPU: the first call
returns ZE_RESULT_ERROR_UNINITIALIZED and the second one faults inside the loader."""

import ctypes
import faulthandler
import logging

faulthandler.enable()
logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("repro")


class InitDriverTypeDesc(ctypes.Structure):
    _fields_ = [("stype", ctypes.c_uint32), ("pNext", ctypes.c_void_p), ("flags", ctypes.c_uint32)]


loader = ctypes.CDLL("libze_loader.so.1")
for attempt in range(2):
    desc = InitDriverTypeDesc(stype=0x00020021, pNext=None, flags=1)
    count = ctypes.c_uint32(0)
    status = loader.zeInitDrivers(ctypes.byref(count), None, ctypes.byref(desc)) & 0xFFFFFFFF
    log.info("call %d: status 0x%08x, %d drivers", attempt, status, count.value)
