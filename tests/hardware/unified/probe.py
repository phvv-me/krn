"""What a CUDA device's memory is and what each kind of allocation costs a krn kernel on it.

Run as `python -m tests.hardware.unified.probe [count]` on a CUDA host. It logs the device's memory facts, then for each
allocation kind (device memory, managed memory, mapped pinned memory, registered host memory, plain pageable memory)
the time to fill `count` float32 values from the host, a krn kernel's bandwidth reading and writing them, the time to
read them back into numpy, and the host and device bytes each kind took.
"""

import ctypes
import logging
import statistics
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import krn
from krn import empty_like, items, kernel
from krn import types as T
from krn._devices.allocation import Allocation, Provider, Route
from krn._internals.layout import ViewDescriptor
from krn.profile.providers.nv.bindings import driver as cu
from krn.runtime.cuda_backend import CUDADevice, CUDATensor, _Storage
from krn.runtime.permission import Permission

from .held import Held

log = logging.getLogger("unified")
FACTS = (
    "integrated",
    "managed_memory",
    "concurrent_managed_access",
    "pageable_memory_access",
    "pageable_memory_access_uses_host_page_tables",
    "direct_managed_mem_access_from_host",
    "host_native_atomic_supported",
    "can_use_host_pointer_for_registered_mem",
    "can_map_host_memory",
    "host_register_supported",
    "memory_pools_supported",
    "unified_addressing",
)
CALLS = 20


@kernel
def double(x, out):
    for i in items(x.shape[0]):
        out[i] = x[i] * 2.0


@kernel
def reread(x, rounds: int):
    out = empty_like(x)
    for i in items(x.shape[0]):
        total = x[i]
        for r in range(1, rounds):
            total += x[(i + r * 7919) % x.shape[0]]
        out[i] = total
    return out


@dataclass(frozen=True)
class Kind:
    """One allocation kind: its device address, a host view when the host can read it in place, and its release."""

    name: str
    device: int
    host: np.ndarray | None
    release: Callable[[], None]

    def fill(self, source: np.ndarray) -> None:
        """Write `source`, a float32 vector of shape (n,) for this memory's n values, into it from the host."""
        if self.host is None:
            checked((cu.cuMemcpyHtoD(self.device, source.ctypes.data, source.nbytes)[0], None))
        else:
            np.copyto(self.host, source)

    def read(self, sink: np.ndarray) -> None:
        """Copy this memory into `sink`, a float32 vector of shape (n,) for its n values, on the host."""
        if self.host is None:
            checked((cu.cuMemcpyDtoH(sink.ctypes.data, self.device, sink.nbytes)[0], None))
        else:
            np.copyto(sink, self.host)


def checked[R](result: tuple[cu.CUresult, R]) -> R:
    status, value = result
    if status != cu.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"CUDA driver call failed: {status}")
    return value


def view(address: int, count: int) -> np.ndarray:
    """The float32 vector of shape (count,) at the host address `address`, with no copy."""
    return np.frombuffer((ctypes.c_float * count).from_address(address), np.float32)


def resident() -> int:
    """This process's resident host bytes now, from /proc."""
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1]) * 1024
    raise RuntimeError("no VmRSS in /proc/self/status")


def device_used() -> int:
    status, free, total = cu.cuMemGetInfo()
    checked((status, None))
    return total - free


def describe(device: CUDADevice) -> dict[str, bool | None]:
    """Log the device's memory facts and return them by name; None where the driver does not report one."""
    properties = device.native.core.properties
    total = checked(cu.cuDeviceTotalMem(device.native.core.device_id))
    log.info(
        "%s (%s): total %.1f GB, in use %.1f GB", device.name, device.target.arch, total / 1e9, device_used() / 1e9
    )
    facts = {name: getattr(properties, name, None) for name in FACTS}
    for name, fact in facts.items():
        log.info("  %-46s %s", name, fact)
    return facts


def kinds(count: int, *, pageable: bool) -> dict[str, Callable[[], Kind]]:
    """The allocation kinds of `count` float32 values, plain pageable memory only where kernels read it."""
    nbytes = count * 4

    def device() -> Kind:
        address = int(checked(cu.cuMemAlloc(nbytes)))
        return Kind("device", address, None, lambda: checked((cu.cuMemFree(address)[0], None)))

    def managed() -> Kind:
        address = int(checked(cu.cuMemAllocManaged(nbytes, cu.CUmemAttach_flags.CU_MEM_ATTACH_GLOBAL.value)))
        return Kind("managed", address, view(address, count), lambda: checked((cu.cuMemFree(address)[0], None)))

    def pinned() -> Kind:
        host = int(checked(cu.cuMemHostAlloc(nbytes, 0x02)))
        address = int(checked(cu.cuMemHostGetDevicePointer(host, 0)))
        return Kind("pinned", address, view(host, count), lambda: checked((cu.cuMemFreeHost(host)[0], None)))

    def registered() -> Kind:
        array = np.empty(count, np.float32)
        checked((cu.cuMemHostRegister(array.ctypes.data, nbytes, 0x02)[0], None))
        address = int(checked(cu.cuMemHostGetDevicePointer(array.ctypes.data, 0)))
        return Kind("registered", address, array, lambda: checked((cu.cuMemHostUnregister(array.ctypes.data)[0], None)))

    def plain() -> Kind:
        array = np.empty(count, np.float32)
        return Kind("pageable", array.ctypes.data, array, lambda: None)

    found = {"device": device, "managed": managed, "pinned": pinned, "registered": registered}
    if pageable:
        found["pageable"] = plain
    return found


def tensor(device: CUDADevice, address: int, count: int) -> CUDATensor:
    shape = (count,)
    descriptor = ViewDescriptor.contiguous(shape, itemsize=4, dtype="float32", owner="cuda memory", device="cuda")
    allocation = Allocation(provider=Provider.IMPORTED, pool="probe", producer="probe", route=Route.VIEW)
    return CUDATensor(device, Held(address), T.f32, descriptor, _Storage(allocation, Permission(write=True)))


def seconds(work: Callable[[], None], device: CUDADevice, calls: int = CALLS) -> float:
    """The median wall time of `work` followed by a device synchronization, after three warm calls."""
    for _ in range(3):
        work()
        device.sync()
    times = []
    for _ in range(calls):
        start = time.perf_counter()
        work()
        device.sync()
        times.append(time.perf_counter() - start)
    return statistics.median(times)


def grown(before: tuple[int, int]) -> tuple[float, float]:
    """The host and device gigabytes this process gained since `before`.

    `before` is a (resident, device used) pair of byte counts."""
    return (resident() - before[0]) / 1e9, (device_used() - before[1]) / 1e9


def transfer(first: Kind, second: Kind, device: CUDADevice, source: np.ndarray) -> tuple[float, float, bool]:
    """The seconds to double `first` into `second`, the seconds to read it back, and whether it is right.

    `source` is the float32 vector of shape (n,) that `first` was filled from, so `second` must hold twice it."""
    x, out = tensor(device, first.device, source.size), tensor(device, second.device, source.size)
    doubled = seconds(lambda: double(x, out), device)
    sink = np.empty_like(source)
    read = seconds(lambda: second.read(sink), device, 5)
    return doubled, read, bool(np.array_equal(sink, source * np.float32(2)))


def measure(name: str, make: Callable[[], Kind], device: CUDADevice, source: np.ndarray) -> None:
    """Log the bandwidths and footprint of two buffers of the kind `make` builds, filled from `source`.

    `source` is a float32 vector of shape (n,). The log names the fill, kernel and read bandwidths and the host and
    device bytes the kind took before and after the fill."""
    before = resident(), device_used()
    first, second = make(), make()
    took = grown(before)
    filled = seconds(lambda: first.fill(source), device, 5)
    touched = grown(before)
    doubled, read, correct = transfer(first, second, device, source)
    log.info(
        "%-10s fill %6.1f GB/s  kernel %6.1f GB/s  read %6.1f GB/s  correct %s  host +%5.2f GB (+%5.2f after fill)"
        "  device +%5.2f GB (+%5.2f after fill)",
        name,
        source.nbytes / filled / 1e9,
        2 * source.nbytes / doubled / 1e9,
        source.nbytes / read / 1e9,
        correct,
        took[0],
        touched[0],
        took[1],
        touched[1],
    )
    for buffer in (first, second):
        buffer.release()


def staging(device: CUDADevice, source: np.ndarray) -> None:
    """Time a call reading `source` 1 to 8 times, as a NumPy argument and as a copy.

    `source` is a float32 vector of shape (n,). A device that shares host memory reads the NumPy argument in place; the
    copy is made first with `krn.tensor`. Each call reads its result back."""
    for rounds in (1, 2, 4, 8):
        copied = seconds(lambda rounds=rounds: reread(krn.tensor(source, device=device), rounds).numpy(), device, 10)
        placed = seconds(lambda rounds=rounds: reread(source, rounds).numpy(), device, 10)
        log.info(
            "numpy argument read %d times: in place %.2f ms, copied first %.2f ms (shares host memory: %s)",
            rounds,
            placed * 1e3,
            copied * 1e3,
            device.shares_host,
        )


def pool(device: CUDADevice, count: int) -> None:
    """The time of a call that allocates its output of `count` float32 values, as a timed loop makes one.

    Measured while the device's pool keeps every byte it freed and while it keeps none past each synchronization, with
    the bytes it keeps after each."""
    handle = checked(cu.cuDeviceGetMemPool(device.native.core.device_id))
    threshold = cu.CUmemPool_attribute.CU_MEMPOOL_ATTR_RELEASE_THRESHOLD
    reserved = cu.CUmemPool_attribute.CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT
    x = krn.tensor(np.ones(count, np.float32), device=device)

    def call() -> None:
        double(x, krn.empty((count,), T.f32, device=device))

    for kept in ((1 << 64) - 1, 0):
        checked((cu.cuMemPoolSetAttribute(handle, threshold, cu.cuuint64_t(kept))[0], None))
        took = seconds(call, device)
        log.info(
            "pool keeping %-20d call %7.2f ms (%6.1f GB/s), reserved after %5.2f GB, host %5.2f GB",
            kept,
            took * 1e3,
            8 * count / took / 1e9,
            int(checked(cu.cuMemPoolGetAttribute(handle, reserved))) / 1e9,
            resident() / 1e9,
        )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 1 << 26
    device = krn.device()
    facts = describe(device)
    source = np.random.default_rng(0).random(count, dtype=np.float32)
    log.info("%d float32 values, %.2f GB a buffer, two buffers a kind", count, source.nbytes / 1e9)
    for name, make in kinds(count, pageable=bool(facts["pageable_memory_access"])).items():
        try:
            measure(name, make, device, source)
        except RuntimeError as error:
            log.info("%-10s failed: %s", name, error)
    staging(device, source)
    pool(device, count * 4)


if __name__ == "__main__":
    main()
