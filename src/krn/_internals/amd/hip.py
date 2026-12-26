import ctypes
import threading
from enum import IntEnum
from functools import cache

from ...errors import TargetError

LIBRARIES = ("libamdhip64.so.7", "libamdhip64.so")
REMEDY = "install ROCm's HIP runtime (libamdhip64), which krn calls through ctypes"
NO_DEVICE, NOT_READY, OUT_OF_MEMORY = 100, 600, 2
VOID = ctypes.c_void_p
SIZE = ctypes.c_size_t
INT = ctypes.c_int
UINT = ctypes.c_uint
type Raw = int | bytes | ctypes.Array[ctypes.c_char] | None
SIGNATURES = {
    "hipInit": (UINT,),
    "hipGetDeviceCount": (VOID,),
    "hipDeviceGetName": (ctypes.c_char_p, INT, INT),
    "hipDeviceGetPCIBusId": (ctypes.c_char_p, INT, INT),
    "hipDeviceGetAttribute": (VOID, INT, INT),
    "hipDeviceTotalMem": (VOID, INT),
    "hipMemGetInfo": (VOID, VOID),
    "hipRuntimeGetVersion": (VOID,),
    "hipSetDevice": (INT,),
    "hipMalloc": (VOID, SIZE),
    "hipFree": (VOID,),
    "hipHostMalloc": (VOID, SIZE, UINT),
    "hipHostFree": (VOID,),
    "hipMemcpyAsync": (VOID, VOID, SIZE, INT, VOID),
    "hipMemsetAsync": (VOID, INT, SIZE, VOID),
    "hipStreamCreate": (VOID,),
    "hipStreamDestroy": (VOID,),
    "hipStreamSynchronize": (VOID,),
    "hipStreamWaitEvent": (VOID, VOID, UINT),
    "hipEventCreate": (VOID,),
    "hipEventDestroy": (VOID,),
    "hipEventRecord": (VOID, VOID),
    "hipEventSynchronize": (VOID,),
    "hipEventQuery": (VOID,),
    "hipEventElapsedTime": (VOID, VOID, VOID),
    "hipModuleLoadData": (VOID, ctypes.c_char_p),
    "hipModuleGetFunction": (VOID, VOID, ctypes.c_char_p),
    "hipModuleLaunchKernel": (VOID, UINT, UINT, UINT, UINT, UINT, UINT, UINT, VOID, VOID, VOID),
}


class Attribute(IntEnum):
    """The `hipDeviceAttribute_t` values krn reads, as ROCm 7.1's `hip_runtime_api.h` numbers them."""

    MAX_GRID_X = 29
    MAX_GRID_Y = 30
    MAX_GRID_Z = 31
    MAX_THREADS_PER_BLOCK = 56
    MULTIPROCESSORS = 63
    SHARED_PER_BLOCK = 74
    WARP_SIZE = 87


class Copy(IntEnum):
    """`hipMemcpyKind`."""

    HOST_TO_DEVICE = 1
    DEVICE_TO_HOST = 2
    DEVICE_TO_DEVICE = 3


class HIPError(RuntimeError):
    """A HIP call returned a status other than success: `status` is its number and `call` the entry point."""

    def __init__(self, call: str, status: int, text: str) -> None:
        super().__init__(f"{call} returned {status}: {text}")
        self.call, self.status = call, status


class HIP:
    """HIP's runtime through ctypes on libamdhip64: the devices, their memory, streams and events, and the modules a
    launch loads. Handles are plain integers, as HIP hands them out."""

    def __init__(self, library: ctypes.CDLL) -> None:
        self._library = library
        self._current = threading.local()
        self._entries = {name: getattr(library, name) for name in SIGNATURES}
        for name, arguments in SIGNATURES.items():
            self._entries[name].argtypes = arguments
        library.hipGetErrorString.restype = ctypes.c_char_p
        self._call("hipInit", 0)

    def _call(self, name: str, *arguments: Raw) -> None:
        """Call `name`, raising a HIPError when it fails.

        Only a name `SIGNATURES` declares is called: ctypes would pass the 64-bit addresses of any other as 32-bit
        ints, and HIP would write through what is left of them."""
        if status := self._entries[name](*arguments):
            raise HIPError(name, status, self._library.hipGetErrorString(status).decode())

    def _out[C: ctypes.c_int | ctypes.c_size_t | ctypes.c_void_p](self, kind: type[C], name: str, *arguments: Raw) -> C:
        """The value `name` writes through its first argument."""
        found = kind()
        self._call(name, ctypes.addressof(found), *arguments)
        return found

    def count(self) -> int:
        """The devices this process sees, 0 where HIP finds none."""
        try:
            return self._out(INT, "hipGetDeviceCount").value
        except HIPError as error:
            if error.status == NO_DEVICE:
                return 0
            raise

    def version(self) -> int:
        return self._out(INT, "hipRuntimeGetVersion").value

    def name(self, ordinal: int) -> str:
        found = ctypes.create_string_buffer(256)
        self._call("hipDeviceGetName", found, 256, ordinal)
        return found.value.decode()

    def bus(self, ordinal: int) -> str:
        """The PCI address of device `ordinal`, as `domain:bus:device.function`."""
        found = ctypes.create_string_buffer(64)
        self._call("hipDeviceGetPCIBusId", found, 64, ordinal)
        return found.value.decode()

    def attribute(self, attribute: Attribute, ordinal: int) -> int:
        return self._out(INT, "hipDeviceGetAttribute", attribute, ordinal).value

    def memory(self, ordinal: int) -> int:
        """The bytes of device `ordinal`'s memory."""
        return self._out(SIZE, "hipDeviceTotalMem", ordinal).value

    def used(self, ordinal: int) -> int:
        """The bytes of device `ordinal`'s memory in use, by this process and any other."""
        self.use(ordinal)
        free, total = SIZE(), SIZE()
        self._call("hipMemGetInfo", ctypes.addressof(free), ctypes.addressof(total))
        return total.value - free.value

    def use(self, ordinal: int) -> None:
        """Make device `ordinal` the calling thread's current device, which HIP keeps a thread, unless it already is."""
        if getattr(self._current, "ordinal", None) != ordinal:
            self._call("hipSetDevice", ordinal)
            self._current.ordinal = ordinal

    def allocate(self, nbytes: int) -> int:
        """The address of `nbytes` of device memory; a device without them raises `MemoryError`, as every backend
        does, so a library body that finds the device full loses its contest instead of ending the call."""
        try:
            return self._out(VOID, "hipMalloc", nbytes).value or 0
        except HIPError as error:
            if error.status == OUT_OF_MEMORY:
                raise MemoryError(f"the device has no {nbytes} free bytes: {error}") from error
            raise

    def free(self, address: int) -> None:
        self._call("hipFree", address)

    def pin(self, nbytes: int) -> int:
        """The address of `nbytes` of pinned host memory, which a queued copy reaches without blocking the host."""
        return self._out(VOID, "hipHostMalloc", nbytes, 0).value or 0

    def unpin(self, address: int) -> None:
        self._call("hipHostFree", address)

    def copy(self, destination: int, source: int, nbytes: int, kind: Copy, stream: int) -> None:
        """Queue a copy of `nbytes` on `stream`. A copy from pageable host memory returns once HIP has staged it, so
        the host array may change after; one to the host finishes when the stream passes it."""
        self._call("hipMemcpyAsync", destination, source, nbytes, kind, stream)

    def fill(self, destination: int, byte: int, nbytes: int, stream: int) -> None:
        self._call("hipMemsetAsync", destination, byte, nbytes, stream)

    def stream(self) -> int:
        return self._out(VOID, "hipStreamCreate").value or 0

    def destroy_stream(self, stream: int) -> None:
        self._call("hipStreamDestroy", stream)

    def synchronize(self, stream: int) -> None:
        self._call("hipStreamSynchronize", stream)

    def wait(self, stream: int, event: int) -> None:
        """Make later work on `stream` wait for `event`, without blocking the host."""
        self._call("hipStreamWaitEvent", stream, event, 0)

    def event(self) -> int:
        return self._out(VOID, "hipEventCreate").value or 0

    def destroy_event(self, event: int) -> None:
        self._call("hipEventDestroy", event)

    def record(self, event: int, stream: int) -> None:
        self._call("hipEventRecord", event, stream)

    def finish(self, event: int) -> None:
        """Block until the work before `event` has run."""
        self._call("hipEventSynchronize", event)

    def passed(self, event: int) -> bool:
        """Whether the work before `event` has run, without blocking."""
        status = self._entries["hipEventQuery"](event)
        if status in (0, NOT_READY):
            return status == 0
        raise HIPError("hipEventQuery", status, self._library.hipGetErrorString(status).decode())

    def elapsed(self, start: int, stop: int) -> float:
        """Milliseconds between two recorded events, by the device's clock."""
        found = ctypes.c_float()
        self._call("hipEventElapsedTime", ctypes.addressof(found), start, stop)
        return found.value

    def load(self, image: bytes) -> int:
        """The module of the code object `image`, loaded into the calling thread's device."""
        return self._out(VOID, "hipModuleLoadData", image).value or 0

    def function(self, module: int, name: str) -> int:
        return self._out(VOID, "hipModuleGetFunction", module, name.encode()).value or 0

    def launch(
        self,
        ordinal: int,
        function: int,
        grid: tuple[int, int, int],
        block: tuple[int, int, int],
        shared: int,
        stream: int,
        parameters: ctypes.Array[VOID],
    ) -> None:
        """Queue `function` on `stream` of device `ordinal`. `parameters` holds the address of each argument's value,
        which HIP lays out by the code object's own metadata."""
        self.use(ordinal)
        self._call("hipModuleLaunchKernel", function, *grid, *block, shared, stream, ctypes.addressof(parameters), None)


@cache
def hip() -> HIP:
    """The HIP runtime of this process, loaded and initialized once; a TargetError naming the remedy where it is not
    installed."""
    for name in LIBRARIES:
        try:
            library = ctypes.CDLL(name)
        except OSError:
            continue
        return HIP(library)
    raise TargetError("the HIP runtime", "the hip backend", f"none of {', '.join(LIBRARIES)} loads here", REMEDY)
