"""The subset of `cuda.core` (cuda-core 1.2) that the CUDA backend uses."""

import ctypes
from typing import NamedTuple

from cuda.bindings.driver import CUevent, CUkernel, CUmemoryPool, CUstream
from cuda.core import system

class ComputeCapability(NamedTuple):
    major: int
    minor: int

type KernelArgument = (
    ctypes.c_bool
    | ctypes.c_int8
    | ctypes.c_uint8
    | ctypes.c_int16
    | ctypes.c_uint16
    | ctypes.c_int32
    | ctypes.c_uint32
    | ctypes.c_int64
    | ctypes.c_uint64
    | ctypes.c_float
    | ctypes.c_double
)

class DeviceProperties:
    direct_managed_mem_access_from_host: bool
    global_memory_bus_width: int
    max_shared_memory_per_block_optin: int
    memory_clock_rate: int
    pageable_memory_access: bool
    pageable_memory_access_uses_host_page_tables: bool
    warp_size: int
    max_threads_per_multiprocessor: int
    max_blocks_per_multiprocessor: int
    max_registers_per_multiprocessor: int
    max_shared_memory_per_multiprocessor: int
    max_threads_per_block: int
    max_grid_dim_x: int
    max_grid_dim_y: int
    max_grid_dim_z: int
    max_shared_memory_per_block: int
    max_registers_per_block: int
    clock_rate: int
    integrated: bool
    cooperative_launch: bool
    multiprocessor_count: int

class Buffer:
    @classmethod
    def from_handle[Owner](cls, ptr: int, size: int, mr: None = None, owner: Owner | None = None) -> Buffer: ...
    @property
    def handle(self) -> int: ...
    @property
    def size(self) -> int: ...
    def close(self, stream: Stream | None = None) -> None: ...

class EventOptions:
    def __init__(
        self, timing_enabled: bool | None = False, blocking_sync: bool | None = False, ipc_enabled: bool | None = False
    ) -> None: ...

class Event:
    @property
    def handle(self) -> CUevent: ...
    @property
    def is_done(self) -> bool: ...
    def sync(self) -> None: ...
    def __sub__(self, other: Event) -> float: ...

class Stream:
    @classmethod
    def from_handle(cls, handle: int) -> Stream: ...
    @property
    def handle(self) -> CUstream: ...
    def record(self, event: Event | None = None, options: EventOptions | None = None) -> Event: ...
    def wait(self, event_or_stream: Event | Stream) -> None: ...
    def sync(self) -> None: ...

class Device:
    device_id: int
    uuid: str
    pci_bus_id: str
    arch: str
    def __init__(self, device_id: int | None = None) -> None: ...
    @property
    def name(self) -> str: ...
    @property
    def compute_capability(self) -> ComputeCapability: ...
    @property
    def properties(self) -> DeviceProperties: ...
    def set_current(self) -> None: ...
    def to_system_device(self) -> system.Device: ...
    def create_stream(self) -> Stream: ...
    @property
    def memory_resource(self) -> MemoryResource: ...
    def allocate(self, size: int, *, stream: Stream) -> Buffer: ...
    def sync(self) -> None: ...

class KernelOccupancy:
    def max_active_blocks_per_multiprocessor(self, block_size: int, dynamic_shared_memory_size: int) -> int: ...

class Kernel:
    @property
    def occupancy(self) -> KernelOccupancy: ...
    @property
    def handle(self) -> CUkernel: ...

class ObjectCode:
    @property
    def code(self) -> bytes | bytearray: ...
    @classmethod
    def from_cubin(cls, module: bytes, *, name: str = "") -> ObjectCode: ...
    @classmethod
    def from_ptx(cls, module: bytes, *, name: str = "") -> ObjectCode: ...
    def get_kernel(self, name: str) -> Kernel: ...

class ProgramOptions:
    def __init__(
        self,
        arch: str | None = None,
        lineinfo: bool | None = None,
        debug: bool | None = None,
        device_code_optimize: bool | None = None,
        include_path: list[str] | None = None,
        std: str | None = None,
        link_time_optimization: bool | None = None,
        device_float128: bool | None = None,
        relocatable_device_code: bool | None = None,
    ) -> None: ...

class LinkerOptions:
    def __init__(
        self,
        arch: str | None = None,
        lineinfo: bool | None = None,
        debug: bool | None = None,
        verbose: bool | None = None,
    ) -> None: ...

class Linker:
    def __init__(self, *object_codes: ObjectCode, options: LinkerOptions | None = None) -> None: ...
    def get_info_log(self) -> str: ...
    def link(self, target_type: str) -> ObjectCode: ...

class Program:
    def __init__(
        self, code: str | bytes | bytearray, code_type: str, options: ProgramOptions | None = None
    ) -> None: ...
    def compile(self, target_type: str) -> ObjectCode: ...

class LaunchConfig:
    def __init__(
        self,
        grid: int | tuple[int, ...] | None = None,
        cluster: int | tuple[int, ...] | None = None,
        block: int | tuple[int, ...] | None = None,
        shmem_size: int | None = None,
        is_cooperative: bool = False,
        programmatic_stream_serialization: bool = False,
    ) -> None: ...

def launch(stream: Stream, config: LaunchConfig, kernel: Kernel, *kernel_args: KernelArgument) -> None: ...

class MemoryResource:
    def allocate(self, size: int, *, stream: Stream) -> Buffer: ...

class DeviceMemoryResourceAttributes:
    release_threshold: int
    reserved_mem_current: int

class DeviceMemoryResource(MemoryResource):
    @property
    def attributes(self) -> DeviceMemoryResourceAttributes: ...
    @property
    def handle(self) -> CUmemoryPool: ...
