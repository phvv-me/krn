class Error(Exception): ...

class ProcessMemory:
    rss: int

class Process:
    def memory_info(self) -> ProcessMemory: ...

class VirtualMemory:
    total: int
    available: int
    used: int

class DiskUsage:
    total: int
    free: int
    used: int

def cpu_count(logical: bool = True) -> int | None: ...
def virtual_memory() -> VirtualMemory: ...
def disk_usage(path: str) -> DiskUsage: ...
