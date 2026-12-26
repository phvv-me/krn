"""Level Zero by ctypes on Intel's loader (`libze_loader.so.1`): the structures and calls krn's discovery, runtime and
backend use, read from `ze_api.h` 1.15, the first with counter-based events. Each call that fails raises a
`LevelZeroError` naming the call, its result and the driver's own description of the failure."""

import ctypes
import threading
from collections.abc import Callable
from ctypes import byref, c_char, c_char_p, c_int32, c_int64, c_size_t, c_uint8, c_uint32, c_uint64, c_void_p
from functools import cache, cached_property, partial
from typing import ClassVar

from ...errors import DeviceError, HardwareError
from ...hw.enums import Vendor
from ...hw.pci import display_vendors

LIBRARY = "libze_loader.so.1"
REMEDY = "Install Intel's Level Zero loader and GPU compute runtime (level-zero and intel-level-zero-gpu)"

type Argument = ctypes._CData | ctypes._CArgObject | bytes | int | None

FOREVER = c_uint64(0xFFFFFFFFFFFFFFFF)
GPU_DRIVERS = 1
COMPUTE_GROUP = 1
IN_ORDER = 2
ASYNCHRONOUS = 2
FOR_IMMEDIATE_LISTS = 1
HOST_VISIBLE = 4
HOST_SCOPE = 4
IL_SPIRV = 0
ALIGNMENT = 64
LAUNCH = "zeCommandListAppendLaunchKernelWithArguments"
SUCCESS, NOT_READY = 0, 1
MODULE_BUILD_FAILURE = 0x70000004
NO_MEMORY = (0x70000003, 0x78000009)
RESULTS = {
    0x70000001: "ZE_RESULT_ERROR_DEVICE_LOST",
    0x70000002: "ZE_RESULT_ERROR_OUT_OF_HOST_MEMORY",
    0x70000003: "ZE_RESULT_ERROR_OUT_OF_DEVICE_MEMORY",
    0x70000004: "ZE_RESULT_ERROR_MODULE_BUILD_FAILURE",
    0x70010000: "ZE_RESULT_ERROR_INSUFFICIENT_PERMISSIONS",
    0x78000001: "ZE_RESULT_ERROR_UNINITIALIZED",
    0x78000004: "ZE_RESULT_ERROR_INVALID_ARGUMENT",
    0x78000009: "ZE_RESULT_ERROR_UNSUPPORTED_SIZE",
}
FIX = "Check the Level Zero loader and Intel's GPU compute runtime, and that the process may open /dev/dri/renderD*"


class LevelZeroError(DeviceError):
    """A Level Zero call returned a result other than success: `call` names it and `status` is its number."""

    def __init__(self, call: str, status: int, description: str) -> None:
        self.call, self.status, self.description = call, status, description
        named = RESULTS.get(status, "a Level Zero error")
        detail = f": {description}" if description else ""
        super().__init__(f"{call} returned {status:#010x} ({named}){detail}", FIX)


class NoIntelGPU(DeviceError):
    """The system lists no Intel GPU, so the Level Zero loader is not opened: `vendors` are the GPUs it does list."""

    def __init__(self, vendors: frozenset[int]) -> None:
        self.vendors = vendors
        listed = ", ".join(f"{vendor:#06x}" for vendor in sorted(vendors)) or "none"
        super().__init__(
            f"the system lists no Intel GPU among its PCI display controllers (vendors: {listed}), so Level Zero is "
            "not opened",
            "Run on a machine with an Intel GPU, or pick one of the devices krn.devices() lists",
        )


class Chained(ctypes.Structure):
    """A Level Zero descriptor or property structure: its type tag `STYPE` and the chain of extensions after it."""

    STYPE: ClassVar[int] = 0
    _fields_ = [("stype", c_uint32), ("pNext", c_void_p)]

    def __init__(self, **values: int | bytes | None) -> None:
        super().__init__(stype=self.STYPE, **values)


class DriverProperties(Chained):
    STYPE = 0x1
    _fields_ = [("uuid", c_uint8 * 16), ("driverVersion", c_uint32)]


class DeviceProperties(Chained):
    STYPE = 0x00020006
    _fields_ = [
        ("type", c_uint32),
        ("vendorId", c_uint32),
        ("deviceId", c_uint32),
        ("flags", c_uint32),
        ("subdeviceId", c_uint32),
        ("coreClockRate", c_uint32),
        ("maxMemAllocSize", c_uint64),
        ("maxHardwareContexts", c_uint32),
        ("maxCommandQueuePriority", c_uint32),
        ("numThreadsPerEU", c_uint32),
        ("physicalEUSimdWidth", c_uint32),
        ("numEUsPerSubslice", c_uint32),
        ("numSubslicesPerSlice", c_uint32),
        ("numSlices", c_uint32),
        ("timerResolution", c_uint64),
        ("timestampValidBits", c_uint32),
        ("kernelTimestampValidBits", c_uint32),
        ("uuid", c_uint8 * 16),
        ("name", c_char * 256),
    ]


class ComputeProperties(Chained):
    STYPE = 0x4
    _fields_ = [
        ("maxTotalGroupSize", c_uint32),
        ("maxGroupSizeX", c_uint32),
        ("maxGroupSizeY", c_uint32),
        ("maxGroupSizeZ", c_uint32),
        ("maxGroupCountX", c_uint32),
        ("maxGroupCountY", c_uint32),
        ("maxGroupCountZ", c_uint32),
        ("maxSharedLocalMemory", c_uint32),
        ("numSubGroupSizes", c_uint32),
        ("subGroupSizes", c_uint32 * 8),
    ]


class IPVersion(Chained):
    STYPE = 0x1000F
    _fields_ = [("ipVersion", c_uint32)]


class QueueGroupProperties(Chained):
    STYPE = 0x6
    _fields_ = [("flags", c_uint32), ("maxMemoryFillPatternSize", c_size_t), ("numQueues", c_uint32)]


class MemoryProperties(Chained):
    STYPE = 0x7
    _fields_ = [
        ("flags", c_uint32),
        ("maxClockRate", c_uint32),
        ("maxBusWidth", c_uint32),
        ("totalSize", c_uint64),
        ("name", c_char * 256),
    ]


class CacheProperties(Chained):
    STYPE = 0x9
    _fields_ = [("flags", c_uint32), ("cacheSize", c_size_t)]


class PCIAddress(ctypes.Structure):
    _fields_ = [("domain", c_uint32), ("bus", c_uint32), ("device", c_uint32), ("function", c_uint32)]


class PCISpeed(ctypes.Structure):
    _fields_ = [("genVersion", c_int32), ("width", c_int32), ("maxBandwidth", c_int64)]


class PCIProperties(Chained):
    STYPE = 0x10008
    _fields_ = [("address", PCIAddress), ("maxSpeed", PCISpeed)]


class InitDriverTypeDesc(Chained):
    STYPE = 0x00020021
    _fields_ = [("flags", c_uint32)]


class ContextDesc(Chained):
    STYPE = 0xD
    _fields_ = [("flags", c_uint32)]


class QueueDesc(Chained):
    STYPE = 0xE
    _fields_ = [
        ("ordinal", c_uint32),
        ("index", c_uint32),
        ("flags", c_uint32),
        ("mode", c_uint32),
        ("priority", c_uint32),
    ]


class EventDesc(Chained):
    STYPE = 0x2003A
    _fields_ = [("flags", c_uint32), ("signal", c_uint32), ("wait", c_uint32)]


class DeviceAllocDesc(Chained):
    STYPE = 0x15
    _fields_ = [("flags", c_uint32), ("ordinal", c_uint32)]


class HostAllocDesc(Chained):
    STYPE = 0x16
    _fields_ = [("flags", c_uint32)]


class ModuleDesc(Chained):
    STYPE = 0x1B
    _fields_ = [
        ("format", c_uint32),
        ("inputSize", c_size_t),
        ("pInputModule", c_void_p),
        ("pBuildFlags", c_char_p),
        ("pConstants", c_void_p),
    ]


class KernelDesc(Chained):
    STYPE = 0x1D
    _fields_ = [("flags", c_uint32), ("pKernelName", c_char_p)]


class KernelProperties(Chained):
    STYPE = 0x1E
    _fields_ = [
        ("numKernelArgs", c_uint32),
        ("requiredGroupSizeX", c_uint32),
        ("requiredGroupSizeY", c_uint32),
        ("requiredGroupSizeZ", c_uint32),
        ("requiredNumSubGroups", c_uint32),
        ("requiredSubgroupSize", c_uint32),
        ("maxSubgroupSize", c_uint32),
        ("maxNumSubgroups", c_uint32),
        ("localMemSize", c_uint32),
        ("privateMemSize", c_uint32),
        ("spillMemSize", c_uint32),
        ("kid", c_uint8 * 16),
        ("mid", c_uint8 * 16),
    ]


class Extent(ctypes.Structure):
    """The work-items of a group, or the groups of a launch, along each axis."""

    _fields_ = [("x", c_uint32), ("y", c_uint32), ("z", c_uint32)]


class Loader:
    """The Level Zero loader of this process, with its GPU drivers initialized once (`zeInitDrivers`)."""

    def __init__(self) -> None:
        try:
            self.lib = ctypes.CDLL(LIBRARY)
        except OSError as error:
            raise HardwareError(f"{LIBRARY} did not load: {error}", REMEDY) from error
        self.drivers: tuple[c_void_p, ...] = ()
        desc = InitDriverTypeDesc(flags=GPU_DRIVERS)
        self.drivers = self._handles(lambda count, found: self.call("zeInitDrivers", count, found, byref(desc)))

    def call(self, name: str, *arguments: Argument) -> int:
        """Call `name` and return its result, raising on any result but success and `NOT_READY`, which a query of a
        pending event answers."""
        if (status := getattr(self.lib, name)(*arguments) & 0xFFFFFFFF) in (SUCCESS, NOT_READY):
            return status
        raise self.failure(name, status)

    def _description(self) -> str:
        """The driver's description of the last failure on this thread, empty where it gives none."""
        text = c_char_p()
        if not self.drivers or self.lib.zeDriverGetLastErrorDescription(self.drivers[0], byref(text)):
            return ""
        return (text.value or b"").decode(errors="replace").strip()

    def failure(self, name: str, status: int) -> LevelZeroError:
        """The error of a call of `name` that returned `status`, with the driver's words on it."""
        return LevelZeroError(name, status & 0xFFFFFFFF, self._description())

    @staticmethod
    def _handles(
        enumerate_: Callable[[ctypes._CArgObject, ctypes.Array[c_void_p] | None], int],
    ) -> tuple[c_void_p, ...]:
        """The handles of a two-call enumeration: the count first, then the handles, each wrapped as a `c_void_p` so a
        call passes it as a pointer and not as a 32-bit int."""
        count = c_uint32(0)
        enumerate_(byref(count), None)
        found = (c_void_p * count.value)()
        enumerate_(byref(count), found)
        return tuple(c_void_p(handle) for handle in found)

    @cached_property
    def gpus(self) -> tuple[GPU, ...]:
        """Every GPU of every driver, in the drivers' order, each numbered by its place in that order."""
        pairs = [
            (driver, device)
            for driver in self.drivers
            for device in self._handles(lambda count, found, d=driver: self.call("zeDeviceGet", d, count, found))
        ]
        return tuple(GPU(self, driver, device, ordinal) for ordinal, (driver, device) in enumerate(pairs))


@cache
def _started() -> Loader | LevelZeroError | NoIntelGPU:
    """The process's Level Zero loader, or why it did not start.

    The loader is opened only where the system lists an Intel GPU. A failed start is kept and never tried again:
    `zeInitDrivers` of libze_loader 1.28.2 faults on its second call after one that found no driver."""
    if (vendors := display_vendors()) is not None and Vendor.INTEL not in vendors:
        return NoIntelGPU(vendors)
    try:
        return Loader()
    except LevelZeroError as error:
        return error


def loader() -> Loader:
    """The process's Level Zero loader, initialized on the first call; a failed start is raised again.

    A machine Level Zero cannot serve raises a `HardwareError`: no Intel GPU, no loader library, or a failed call."""
    if isinstance(started := _started(), Loader):
        return started
    raise started


class GPU:
    """One GPU of a Level Zero driver: what its driver reports, and the context the process's work on it shares."""

    def __init__(self, loader: Loader, driver: c_void_p, device: c_void_p, ordinal: int) -> None:
        self.loader, self.driver, self.device, self.ordinal = loader, driver, device, ordinal

    @cached_property
    def properties(self) -> DeviceProperties:
        found = DeviceProperties()
        self.loader.call("zeDeviceGetProperties", self.device, byref(found))
        return found

    @cached_property
    def driver_version(self) -> str:
        """The driver's version as Intel packs it: major, minor and build in 8, 8 and 16 bits."""
        found = DriverProperties()
        self.loader.call("zeDriverGetProperties", self.driver, byref(found))
        word = found.driverVersion
        return f"{word >> 24}.{(word >> 16) & 0xFF}.{word & 0xFFFF}"

    @cached_property
    def ip(self) -> tuple[int, int, int]:
        """The graphics IP version: major, minor and revision (20, 2, 0 on Battlemage's G31)."""
        version, found = IPVersion(), DeviceProperties()
        found.pNext = ctypes.addressof(version)
        self.loader.call("zeDeviceGetProperties", self.device, byref(found))
        word = version.ipVersion
        return word >> 22, (word >> 14) & 0xFF, word & 0x3FFF

    @cached_property
    def compute(self) -> ComputeProperties:
        found = ComputeProperties()
        self.loader.call("zeDeviceGetComputeProperties", self.device, byref(found))
        return found

    @cached_property
    def subgroup_sizes(self) -> tuple[int, ...]:
        return tuple(self.compute.subGroupSizes[: self.compute.numSubGroupSizes])

    @cached_property
    def memory_bytes(self) -> int:
        """The device memory every memory module of the GPU holds."""
        return sum(module.totalSize for module in self._listed("zeDeviceGetMemoryProperties", MemoryProperties))

    @cached_property
    def cache_bytes(self) -> int | None:
        """The size of the GPU's last-level cache, the first the driver lists."""
        caches = self._listed("zeDeviceGetCacheProperties", CacheProperties)
        return caches[0].cacheSize if caches else None

    @cached_property
    def pci(self) -> PCIProperties:
        found = PCIProperties()
        self.loader.call("zeDevicePciGetPropertiesExt", self.device, byref(found))
        return found

    @cached_property
    def pci_bus_id(self) -> str:
        address = self.pci.address
        return f"{address.domain:04x}:{address.bus:02x}:{address.device:02x}.{address.function}"

    @cached_property
    def compute_ordinal(self) -> int:
        """The command queue group that runs kernels."""
        groups = self._listed("zeDeviceGetCommandQueueGroupProperties", QueueGroupProperties)
        return next(index for index, group in enumerate(groups) if group.flags & COMPUTE_GROUP)

    @cached_property
    def context(self) -> Context:
        """The one context of this GPU in the process, which every queue, allocation and module of it shares."""
        return Context(self)

    def _listed[S: Chained](self, name: str, kind: type[S]) -> list[S]:
        count = c_uint32(0)
        self.loader.call(name, self.device, byref(count), None)
        found = (kind * count.value)(*(kind() for _ in range(count.value)))
        self.loader.call(name, self.device, byref(count), found)
        return list(found)


class Context:
    """A Level Zero context of one GPU: its memory, its modules and the queues work is appended to."""

    def __init__(self, gpu: GPU) -> None:
        self.gpu, self.loader, self.handle = gpu, gpu.loader, c_void_p()
        self.loader.call("zeContextCreate", gpu.driver, byref(ContextDesc()), byref(self.handle))

    def device_memory(self, nbytes: int) -> int:
        """The address of `nbytes` of device memory, which only the GPU reads and writes; a device without them raises
        `MemoryError`, as every backend does, so a library body that finds the device full loses its contest instead
        of ending the call."""
        address = c_void_p()
        try:
            self.loader.call(
                "zeMemAllocDevice",
                self.handle,
                byref(DeviceAllocDesc()),
                c_size_t(max(nbytes, 1)),
                c_size_t(ALIGNMENT),
                self.gpu.device,
                byref(address),
            )
        except LevelZeroError as error:
            if error.status in NO_MEMORY:
                raise MemoryError(f"the device has no {nbytes} free bytes: {error}") from error
            raise
        return address.value or 0

    def host_memory(self, nbytes: int) -> int:
        """The address of `nbytes` of host memory the GPU reads and writes across the bus."""
        address = c_void_p()
        self.loader.call(
            "zeMemAllocHost",
            self.handle,
            byref(HostAllocDesc()),
            c_size_t(max(nbytes, 1)),
            c_size_t(ALIGNMENT),
            byref(address),
        )
        return address.value or 0

    def free(self, address: int) -> None:
        self.loader.call("zeMemFree", self.handle, c_void_p(address))

    def queue(self) -> Queue:
        """A new in-order queue on the GPU's compute engine: an immediate command list, which submits each command as it
        is appended."""
        return Queue(self)

    def event(self) -> Event:
        """A new event the host can wait for, signaled by the queue it is appended to."""
        return Event(self)

    def module(self, spirv: bytes, flags: str) -> Module:
        """The module the driver builds from a SPIR-V binary with the OpenCL build `flags`. A binary the driver refuses
        raises a `LevelZeroError` whose description is the driver's build log."""
        data = ctypes.create_string_buffer(spirv, len(spirv))
        desc = ModuleDesc(
            format=IL_SPIRV, inputSize=len(spirv), pInputModule=ctypes.addressof(data), pBuildFlags=flags.encode()
        )
        handle, log = c_void_p(), c_void_p()
        create = self.loader.lib.zeModuleCreate
        status = create(self.handle, self.gpu.device, byref(desc), byref(handle), byref(log)) & 0xFFFFFFFF
        size = c_size_t(0)
        self.loader.call("zeModuleBuildLogGetString", log, byref(size), None)
        text = ctypes.create_string_buffer(size.value)
        self.loader.call("zeModuleBuildLogGetString", log, byref(size), text)
        self.loader.call("zeModuleBuildLogDestroy", log)
        if status != SUCCESS:
            raise LevelZeroError("zeModuleCreate", status, text.value.decode(errors="replace").strip())
        return Module(self, handle)


class Module:
    """A module the driver built for one GPU."""

    def __init__(self, context: Context, handle: c_void_p) -> None:
        self.context, self.handle = context, handle

    def kernel(self, name: str) -> Kernel:
        return Kernel(self, name)


class Kernel:
    """One kernel of a module, whose arguments and group size a launch sets before appending it. A kernel holds the
    arguments it was last given and every queue of its device shares it, so a launch holds its lock from the first
    argument to the append."""

    def __init__(self, module: Module, name: str) -> None:
        self.module, self.name, self.handle = module, name, c_void_p()
        desc = KernelDesc(flags=0, pKernelName=name.encode())
        module.context.loader.call("zeKernelCreate", module.handle, byref(desc), byref(self.handle))
        self.lock = threading.Lock()

    @cached_property
    def properties(self) -> KernelProperties:
        found = KernelProperties()
        self.module.context.loader.call("zeKernelGetProperties", self.handle, byref(found))
        return found


class Event:
    """A host-visible event the in-order queue that signals it counts, once, after the work it marks. It names a place
    in that count and owns no memory, so it may be destroyed before it is reached (Level Zero 1.15)."""

    def __init__(self, context: Context) -> None:
        self.loader, self.handle = context.loader, c_void_p()
        desc = EventDesc(flags=FOR_IMMEDIATE_LISTS | HOST_VISIBLE, signal=HOST_SCOPE, wait=HOST_SCOPE)
        device = context.gpu.device
        self.loader.call("zeEventCounterBasedCreate", context.handle, device, byref(desc), byref(self.handle))

    def __del__(self) -> None:
        if self.handle:
            self.loader.lib.zeEventDestroy(self.handle)

    def reached(self) -> bool:
        return self.loader.call("zeEventQueryStatus", self.handle) == SUCCESS

    def wait(self) -> None:
        self.loader.call("zeEventHostSynchronize", self.handle, FOREVER)


class Queue:
    """An in-order immediate command list on a GPU's compute engine. A lock keeps one thread appending at a time, which
    the driver requires of a command list."""

    def __init__(self, context: Context) -> None:
        self.context, self.loader, self.handle = context, context.loader, c_void_p()
        desc = QueueDesc(ordinal=context.gpu.compute_ordinal, index=0, flags=IN_ORDER, mode=ASYNCHRONOUS, priority=0)
        device = context.gpu.device
        self.loader.call("zeCommandListCreateImmediate", context.handle, device, byref(desc), byref(self.handle))
        self.lock = threading.Lock()

    def copy(self, destination: int, source: int, nbytes: int) -> None:
        """Append a copy of `nbytes` between two addresses, of device, host or pageable host memory."""
        with self.lock:
            self.loader.call(
                "zeCommandListAppendMemoryCopy",
                self.handle,
                c_void_p(destination),
                c_void_p(source),
                c_size_t(nbytes),
                None,
                0,
                None,
            )

    def signal(self, event: Event) -> None:
        """Append the signal of `event`, which it reaches once the work appended before it is done."""
        with self.lock:
            self.loader.call("zeCommandListAppendSignalEvent", self.handle, event.handle)

    def wait(self, event: Event) -> None:
        """Hold the work appended after this until `event` is reached."""
        with self.lock:
            self.loader.call("zeCommandListAppendWaitOnEvents", self.handle, c_uint32(1), byref(event.handle))

    def timestamp(self, address: int) -> None:
        """Append a write of the GPU's global timestamp into the 8 bytes at `address`, after the work before it."""
        with self.lock:
            self.loader.call("zeCommandListAppendWriteGlobalTimestamp", self.handle, c_void_p(address), None, 0, None)

    def sync(self) -> None:
        """Block until every command appended so far has run."""
        self.loader.call("zeCommandListHostSynchronize", self.handle, FOREVER)


class Append:
    """A launch of `count` groups of `group` work-items on a queue, appended by one driver call each time it is called.

    The call sets the group size and every argument, which it reads at `addresses`. Setting them one by one took 17 us
    a launch of eight arguments on an Arc Pro B70's host, and this takes 4 (2026-12-25)."""

    __slots__ = ("_append", "_kernel", "_queue")

    def __call__(self) -> None:
        with self._queue.lock, self._kernel.lock:
            status = self._append()
        if status:
            raise self._queue.loader.failure(LAUNCH, status)

    def __init__(
        self,
        queue: Queue,
        kernel: Kernel,
        group: tuple[int, int, int],
        count: tuple[int, int, int],
        addresses: ctypes.Array[c_void_p],
    ) -> None:
        self._queue, self._kernel, append = queue, kernel, getattr(queue.loader.lib, LAUNCH)
        shape = Extent(*count), Extent(*group)
        self._append = partial(append, queue.handle, kernel.handle, *shape, addresses, None, None, 0, None)
